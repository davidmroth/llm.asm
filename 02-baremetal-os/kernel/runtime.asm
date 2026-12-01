; ============================================================================
; os/runtime.asm — Bare-Metal Platform Layer (Bump Allocator + String/Fmt API)
;
; Drop-in bare-metal replacement for src/syscalls.asm:
;   - sys_write_all -> unified COM1 + VGA console output
;   - sys_mmap_anon -> 64-byte-aligned AVX2-zeroed bump allocator over the
;                      largest free physical RAM region from Multiboot mmap
;   - sys_clock_ns  -> PIT-calibrated RDTSC nanosecond timer
;   - String & number formatting/parsing utilities (identical ABI to Phase 1)
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

extern _kernel_end
extern pdpt_table
extern console_write
extern timer_ns

section .text

global mem_init
global sys_mmap_anon
global sys_munmap
global sys_write_all
global sys_clock_ns
global str_len
global str_eq
global parse_u64
global parse_f32
global write_cstr
global write_u64
global write_f64_2dp
global write_hex64_raw

global g_total_ram_mb
global g_heap_base
global g_heap_cur
global g_heap_end
global g_arena_used_mb

; ----------------------------------------------------------------------------
; int64 mem_init(const void *mbi in rdi, uint64 mod_start in rsi, uint64 mod_end in rdx)
; Finds the largest usable Multiboot RAM span that does not overlap the kernel
; or the model module. Spans below 0xF0000000 are already identity-mapped.
; A larger span above 4 GiB is mapped with 2 MiB pages, up to 1 GiB, because
; the 614 MiB model leaves too little contiguous DRAM below the firmware hole
; for the KV arena. Returns 0 on success, -1 if no usable heap remains.
; ----------------------------------------------------------------------------
mem_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    ; Align mod_start down to 4 KiB, mod_end up to 4 KiB
    and     rsi, -4096
    add     rdx, 4095
    and     rdx, -4096
    mov     r12, rsi                    ; mod_start_aligned
    mov     r13, rdx                    ; mod_end_aligned

    ; Minimum heap floor = max(0x00200000, align_up(_kernel_end, 4096))
    lea     rax, [rel _kernel_end]
    add     rax, 4095
    and     rax, -4096
    cmp     rax, 0x00200000
    jae     .floor_ok
    mov     rax, 0x00200000
.floor_ok:
    mov     r14, rax                    ; min_floor

    ; Track best free region [best_start, best_end) and total usable RAM bytes
    xor     r15d, r15d                  ; best_size = 0
    mov     qword [rel g_heap_base], 0
    mov     qword [rel g_heap_end], 0
    mov     qword [rel low_heap_base], 0
    mov     qword [rel low_heap_end], 0
    mov     qword [rel low_heap_size], 0
    mov     qword [rel total_ram_bytes], 0

    ; Check Multiboot mmap flag (bit 6 = 0x40)
    mov     eax, [rdi + MBI_FLAGS]
    test    eax, 0x40
    jz      .fallback_mem_upper

    mov     ebx, [rdi + MBI_MMAP_ADDR]  ; cur ptr (32-bit phys addr)
    mov     ebp, [rdi + MBI_MMAP_LENGTH]
    add     rbp, rbx                    ; end ptr

.mmap_lp:
    cmp     rbx, rbp
    jae     .mmap_done

    ; Multiboot mmap entry:
    ;   [rbx + 0]  = uint32 size (size of entry excluding this 4-byte field)
    ;   [rbx + 4]  = uint64 base_addr
    ;   [rbx + 12] = uint64 length
    ;   [rbx + 20] = uint32 type (1 = usable RAM)
    mov     eax, [rbx + 20]
    cmp     eax, 1
    jne     .mmap_next

    mov     r8,  [rbx + 4]              ; region start
    mov     r9,  [rbx + 12]             ; region length
    add     [rel total_ram_bytes], r9
    lea     r9,  [r8 + r9]              ; region end = start + length
    call    clip_region

.mmap_next:
    mov     eax, [rbx + 0]              ; entry size
    add     rbx, rax
    add     rbx, 4
    jmp     .mmap_lp

.fallback_mem_upper:
    ; Use MBI_MEM_UPPER (KiB above 1 MiB)
    mov     eax, [rdi + MBI_MEM_UPPER]
    shl     rax, 10                     ; bytes above 1 MiB
    lea     r9, [rax + 0x00100000]
    mov     [rel total_ram_bytes], r9
    mov     rax, 0xF0000000
    cmp     r9, rax
    jbe     .fb_span
    mov     r9, rax
.fb_span:
    mov     r8, r14
    call    offer_span

.mmap_done:
    ; A winning span above 4 GiB is not in the boot identity map yet.
    mov     rax, [rel g_heap_base]
    mov     rcx, 0x100000000            ; cmp has no 64-bit immediate
    cmp     rax, rcx
    jb      .heap_chosen
    call    map_high_heap
    test    eax, eax
    jns     .heap_chosen
    mov     rax, [rel low_heap_base]
    mov     [rel g_heap_base], rax
    mov     rax, [rel low_heap_end]
    mov     [rel g_heap_end], rax

.heap_chosen:
    ; Align heap_base up to 4096 bytes
    mov     rax, [rel g_heap_base]
    add     rax, 4095
    and     rax, -4096
    cmp     rax, [rel g_heap_end]
    jae     .err
    mov     [rel g_heap_base], rax
    mov     [rel g_heap_cur], rax
    mov     r15, [rel g_heap_end]
    sub     r15, rax

    ; Compute g_total_ram_mb = (total_ram_bytes + 524288) >> 20
    mov     rax, [rel total_ram_bytes]
    add     rax, 524288
    shr     rax, 20
    mov     [rel g_total_ram_mb], rax

    cmp     r15, 0x01000000             ; need at least 16 MiB free
    jb      .err
    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; clip_region(start r8, end r9)
; Splits one usable region into the low identity window and the high-RAM
; window, then offers each piece. The APIC / firmware hole is neither.
; ----------------------------------------------------------------------------
clip_region:
    push    r8
    push    r9
    mov     rax, r14
    cmp     r8, rax
    jae     .low_start
    mov     r8, rax
.low_start:
    mov     rax, 0xF0000000
    cmp     r9, rax
    jbe     .low_end
    mov     r9, rax
.low_end:
    call    offer_span
    pop     r9
    pop     r8
    mov     rax, 0x100000000
    cmp     r8, rax
    jae     .high_start
    mov     r8, rax
.high_start:
    mov     rax, 0x1000000000           ; ignore DRAM above 64 GiB
    cmp     r9, rax
    jbe     .high_end
    mov     r9, rax
.high_end:
    jmp     offer_span

; ----------------------------------------------------------------------------
; offer_span(start r8, end r9)
; Removes the model module from the span, then records what remains.
; ----------------------------------------------------------------------------
offer_span:
    cmp     r9, r8
    jbe     .empty
    cmp     r13, r12
    jbe     note_span
    cmp     r9, r12
    jbe     note_span
    cmp     r8, r13
    jae     note_span
    push    r9
    mov     r9, r12
    call    note_span
    pop     r9
    mov     r8, r13
    jmp     note_span
.empty:
    ret

; ----------------------------------------------------------------------------
; note_span(start r8, end r9)
; Keeps the largest span, and separately the largest span already mapped
; below the firmware hole, for use when the high-RAM map cannot be built.
; ----------------------------------------------------------------------------
note_span:
    cmp     r9, r8
    jbe     .ret
    mov     rcx, r9
    sub     rcx, r8
    cmp     rcx, r15
    jbe     .chk_low
    mov     r15, rcx
    mov     [rel g_heap_base], r8
    mov     [rel g_heap_end], r9
.chk_low:
    mov     rax, 0xF0000000
    cmp     r9, rax
    ja      .ret
    cmp     rcx, [rel low_heap_size]
    jbe     .ret
    mov     [rel low_heap_size], rcx
    mov     [rel low_heap_base], r8
    mov     [rel low_heap_end], r9
.ret:
    ret

; ----------------------------------------------------------------------------
; int32 map_high_heap(void)
; Identity-maps up to 1 GiB of the largest unmapped run inside the high span.
; A GOP scanout page is already present and is left alone; the run continues
; after it. Returns 0, or -1 if no 16 MiB run can be mapped.
; ----------------------------------------------------------------------------
map_high_heap:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r14, [rel g_heap_base]
    add     r14, 0x1FFFFF
    and     r14, -0x200000
    mov     r15, [rel g_heap_end]
    and     r15, -0x200000
    cmp     r15, r14
    jbe     .fail
    call    find_high_run
    test    eax, eax
    js      .fail
    xor     r13d, r13d
    mov     r12, r14

.commit:
    cmp     r12, r15
    jae     .mapped
    mov     rcx, r12
    shr     rcx, 30
    call    ensure_heap_pd
    test    eax, eax
    jz      .fail
    mov     rax, r12
    shr     rax, 21
    and     eax, 511
    mov     rdx, r12
    or      rdx, 0x83                   ; present, writable, 2 MiB, write-back
    mov     [rbx + rax*8], rdx
    add     r12, 0x200000
    jmp     .commit

.mapped:
    mov     [rel g_heap_base], r14
    mov     [rel g_heap_end], r15
    mov     rax, cr3
    mov     cr3, rax
    xor     eax, eax
    jmp     .ret
.fail:
    mov     eax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; find_high_run(start r14, end r15) -> r14 = run base, r15 = run end, eax = 0
; The run is the longest contiguous unmapped span, capped at 1 GiB. eax = -1
; when that span is under 16 MiB. r8 holds the open-run base, r9 its length,
; r10 the best base, and r11 the best length.
; ----------------------------------------------------------------------------
find_high_run:
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    xor     r9d, r9d
    xor     r10d, r10d
    xor     r11d, r11d
    mov     r12, r14

.scan:
    cmp     r12, r15
    jae     .choose
    mov     rdi, r12
    call    high_page_free
    test    eax, eax
    jz      .gap
    test    r9, r9
    jnz     .grow
    mov     r8, r12
.grow:
    add     r9, 0x200000
    cmp     r9, r11
    jbe     .step
    mov     r11, r9
    mov     r10, r8
    cmp     r11, 0x40000000
    jae     .choose
    jmp     .step
.gap:
    xor     r9d, r9d
.step:
    add     r12, 0x200000
    jmp     .scan

.choose:
    cmp     r11, 0x01000000
    jb      .none
    cmp     r11, 0x40000000
    jbe     .keep
    mov     r11, 0x40000000
.keep:
    mov     r14, r10
    lea     r15, [r10 + r11]
    xor     eax, eax
    jmp     .out
.none:
    mov     eax, -1
.out:
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    ret

; ----------------------------------------------------------------------------
; high_page_free(phys in rdi) -> eax = 1 when no present leaf covers that
; 2 MiB page. A missing directory means the whole 1 GiB window is still free.
; ----------------------------------------------------------------------------
high_page_free:
    mov     rcx, rdi
    shr     rcx, 30
    cmp     rcx, 512
    jae     .no
    lea     rdx, [rel pdpt_table]
    mov     rax, [rdx + rcx*8]
    test    al, 1
    jz      .yes
    test    al, 0x80
    jnz     .no
    and     rax, -4096
    mov     rcx, rdi
    shr     rcx, 21
    and     ecx, 511
    mov     eax, [rax + rcx*8]
    test    al, 1
    jnz     .no
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; ensure_heap_pd(pdpt index in rcx) -> eax = 1 and rbx = page directory, or 0
; Reuses a directory the framebuffer mapper already installed. Allocates at
; most two directories from heap_pd for windows the firmware left unmapped.
; ----------------------------------------------------------------------------
ensure_heap_pd:
    lea     rdx, [rel pdpt_table]
    mov     rax, [rdx + rcx*8]
    test    al, 1
    jz      .alloc
    test    al, 0x80                   ; a 1 GiB page has no directory to edit
    jnz     .no
    and     rax, -4096
    mov     rbx, rax
    mov     eax, 1
    ret
.alloc:
    cmp     r13, 2
    jae     .no
    lea     rbx, [rel heap_pd]
    mov     rax, r13
    shl     rax, 12
    add     rbx, rax
    inc     r13
    push    rdi
    push    rcx
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, 512
    cld
    rep     stosq
    pop     rcx
    pop     rdi
    mov     rax, rbx
    or      rax, 3
    mov     [rdx + rcx*8], rax
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; void *sys_mmap_anon(uint64 size in rdi)
; Allocates 64-byte-aligned zeroed memory from the bare-metal physical arena.
; Returns pointer on success, -1 on OOM.
; ----------------------------------------------------------------------------
sys_mmap_anon:
    mov     rax, [rel g_heap_cur]
    add     rax, 63
    and     rax, -64                    ; aligned start ptr

    mov     rcx, rdi
    add     rcx, 63
    and     rcx, -64                    ; aligned size (multiple of 64 bytes)

    lea     rdx, [rax + rcx]
    cmp     rdx, [rel g_heap_end]
    ja      .oom

    mov     [rel g_heap_cur], rdx

    ; Track allocated MiB for banner display
    mov     r8, rdx
    sub     r8, [rel g_heap_base]
    add     r8, 524288
    shr     r8, 20
    mov     [rel g_arena_used_mb], r8

    ; Fast AVX2 zeroing (64 bytes per iteration; rax is 64B aligned, rcx is 64B mult)
    vxorps  ymm0, ymm0, ymm0
    mov     r8, rax
    mov     r9, rcx
.zero_lp:
    test    r9, r9
    jz      .zero_done
    vmovdqa [r8], ymm0
    vmovdqa [r8 + 32], ymm0
    add     r8, 64
    sub     r9, 64
    jmp     .zero_lp
.zero_done:
    vzeroupper
    ret

.oom:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; int64 sys_munmap(void *addr, uint64 size) -> no-op in bare-metal bump arena
; ----------------------------------------------------------------------------
sys_munmap:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; int64 sys_write_all(int fd, const void *buf, uint64 len)
; Routes stdout/stderr directly to our bare-metal console (COM1 + VGA).
; ----------------------------------------------------------------------------
sys_write_all:
    mov     rdi, rsi
    mov     rsi, rdx
    call    console_write
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; uint64 sys_clock_ns(void)
; ----------------------------------------------------------------------------
sys_clock_ns:
    jmp     timer_ns

; ============================================================================
; String & Numeric Formatting / Parsing Helpers (Identical ABI to Phase 1)
; ============================================================================

str_len:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .ret
    inc     rax
    jmp     .lp
.ret:
    ret

str_eq:
.lp:
    movzx   eax, byte [rdi]
    movzx   edx, byte [rsi]
    cmp     al, dl
    jne     .ne
    test    al, al
    jz      .eq
    inc     rdi
    inc     rsi
    jmp     .lp
.eq:
    mov     eax, 1
    ret
.ne:
    xor     eax, eax
    ret

parse_u64:
    xor     eax, eax
.lp:
    movzx   edx, byte [rdi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .done
    imul    rax, rax, 10
    add     rax, rdx
    inc     rdi
    jmp     .lp
.done:
    ret

parse_f32:
    vxorps  xmm0, xmm0, xmm0
    vmovsd  xmm1, [rel d_ten]
    xor     ecx, ecx
    cmp     byte [rdi], '-'
    jne     .int_lp
    mov     ecx, 1
    inc     rdi
.int_lp:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .check_dot
    vmulsd  xmm0, xmm0, xmm1
    vcvtsi2sd xmm2, xmm2, eax
    vaddsd  xmm0, xmm0, xmm2
    inc     rdi
    jmp     .int_lp
.check_dot:
    cmp     byte [rdi], '.'
    jne     .finish
    inc     rdi
    vmovsd  xmm3, [rel d_tenth]
.frac_lp:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .finish
    vcvtsi2sd xmm2, xmm2, eax
    vmulsd  xmm2, xmm2, xmm3
    vaddsd  xmm0, xmm0, xmm2
    vmulsd  xmm3, xmm3, [rel d_tenth]
    inc     rdi
    jmp     .frac_lp
.finish:
    test    ecx, ecx
    jz      .to_f32
    vxorpd  xmm0, xmm0, [rel d_signbit]
.to_f32:
    vcvtsd2ss xmm0, xmm0, xmm0
    ret

write_cstr:
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12, rsi
    mov     rdi, rsi
    call    str_len
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, rax
    call    sys_write_all
    pop     r12
    pop     rbx
    ret

write_u64:
    push    rbx
    sub     rsp, 32
    mov     ebx, edi
    mov     rax, rsi
    lea     rcx, [rsp + 31]
    mov     r8, rcx
    mov     r9d, 10
    test    rax, rax
    jnz     .lp
    dec     rcx
    mov     byte [rcx], '0'
    jmp     .emit
.lp:
    xor     edx, edx
    div     r9
    add     dl, '0'
    dec     rcx
    mov     [rcx], dl
    test    rax, rax
    jnz     .lp
.emit:
    mov     edi, ebx
    mov     rsi, rcx
    mov     rdx, r8
    sub     rdx, rcx
    call    sys_write_all
    add     rsp, 32
    pop     rbx
    ret

write_f64_2dp:
    push    rbx
    push    r12
    sub     rsp, 24
    mov     ebx, edi
    vmulsd  xmm0, xmm0, [rel d_100]
    vaddsd  xmm0, xmm0, [rel d_half]
    vcvttsd2si rax, xmm0
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 100
    div     rcx
    mov     r12, rdx
    mov     edi, ebx
    mov     rsi, rax
    call    write_u64
    mov     byte [rsp], '.'
    mov     rax, r12
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     al, '0'
    add     dl, '0'
    mov     [rsp + 1], al
    mov     [rsp + 2], dl
    mov     edi, ebx
    mov     rsi, rsp
    mov     edx, 3
    call    sys_write_all
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

; void write_hex64_raw(uint64 val in rdi) — prints 8 or 16 hex digits (no 0x prefix)
write_hex64_raw:
    push    rbx
    sub     rsp, 24
    mov     rax, rdi
    lea     rbx, [rel hex_digits]
    ; Print compact: 8 digits if upper 32 bits == 0, else 16 digits
    mov     rcx, rax
    shr     rcx, 32
    test    ecx, ecx
    jz      .hex8
    mov     ecx, 16
    jmp     .gen
.hex8:
    mov     ecx, 8
.gen:
    mov     r8d, ecx
    lea     rdx, [rsp + rcx]
.lp:
    dec     rdx
    mov     r9, rax
    and     r9d, 0x0F
    mov     r9b, [rbx + r9]
    mov     [rdx], r9b
    shr     rax, 4
    dec     ecx
    jnz     .lp
    mov     rdi, rsp
    mov     rsi, r8
    call    console_write
    add     rsp, 24
    pop     rbx
    ret

section .rodata
align 16
d_ten:      dq 10.0
d_tenth:    dq 0.1
d_100:      dq 100.0
d_half:     dq 0.5
d_signbit:  dq 0x8000000000000000, 0
hex_digits: db "0123456789ABCDEF"

section .bss
alignb 8
total_ram_bytes: resq 1
g_total_ram_mb:  resq 1
g_heap_base:     resq 1
g_heap_cur:      resq 1
g_heap_end:      resq 1
g_arena_used_mb: resq 1
low_heap_base:   resq 1
low_heap_end:    resq 1
low_heap_size:   resq 1

alignb 4096
heap_pd:         resb 2 * 4096          ; two 1 GiB windows for the KV arena above 4 GiB
