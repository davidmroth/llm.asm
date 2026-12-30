; layer_dump.asm — Opt-in per-layer residual and router dumps.
; Serial decode and batched prefill write the same 32-byte header used by
; prefill_dump.asm, plus a router sidecar. Dumps stay off unless the CLI
; sets g_layer_dump. Only decode inputs 0 and 13 after g_layer_dump_origin
; are saved, which is enough to locate the first grouped mismatch.

bits 64
default rel

%include "constants.inc"

extern cuda_dtoh
extern cuda_stream_sync
extern sys_mmap_anon
extern sys_munmap
extern sys_openat_wr
extern sys_close
extern sys_write_all
extern sys_exit_group
extern str_len
extern g_stream
extern g_pos_host
extern g_pf_start_pos
extern g_pf_B
extern split_layer

%define DUMP_MAGIC 0x31524650
%define ROUTER_MAGIC 0x3152444C
%define DUMP_HEADER 32
%define DUMP_STEP_A 0
%define DUMP_STEP_B 13

section .bss
alignb 8
global g_layer_dump
global g_layer_dump_origin
global g_force_batched_verify
g_layer_dump:           resb 1
g_force_batched_verify: resb 1
alignb 4
g_layer_dump_origin:    resd 1

; The diagnostic runs in a private directory so a new run cannot read stale
; rows or overwrite another process's files in a shared /tmp.
section .data
dump_path:      db "ld-"
path_kind:      db "s-"
path_step:      db "00-L"
path_layer:     db "00-"
path_stage:     db "A."
path_extension: db "bin", 0

section .rodata
dump_mmap:      db "layer dump: mmap failed", 10, 0
dump_open:      db "layer dump: open failed", 10, 0
dump_write:     db "layer dump: write failed", 10, 0

section .text

; void layer_dump_set_origin(uint32 prompt_len)
global layer_dump_set_origin
layer_dump_set_origin:
    mov     [rel g_layer_dump_origin], edi
    ret

; eax = 1 when this absolute position is a watched decode input.
dump_is_watched:
    mov     eax, edi
    cmp     dword [rel g_layer_dump_origin], 0
    je      .no
    sub     eax, [rel g_layer_dump_origin]
    jc      .no
    cmp     eax, DUMP_STEP_A
    je      .yes
    cmp     eax, DUMP_STEP_B
    je      .yes
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; edi = value 0-99, rsi = two-digit destination.
write_two_digits:
    mov     eax, edi
    mov     ecx, 10
    xor     edx, edx
    div     ecx
    add     al, '0'
    add     dl, '0'
    mov     [rsi], al
    mov     [rsi + 1], dl
    ret

; dil = kind 's'/'b', esi = step, edx = layer, cl = stage, r8 = ".bin"/".ids"
; Builds ld-{s|b}-{00|13}-L{ll}-{A|E|R}.{bin|ids}
build_dump_path:
    push    rbx
    mov     ebx, edx
    mov     [rel path_kind], dil
    mov     [rel path_stage], cl
    mov     eax, [r8]
    mov     [rel path_extension], eax
    mov     edi, esi
    lea     rsi, [rel path_step]
    call    write_two_digits
    mov     edi, ebx
    lea     rsi, [rel path_layer]
    pop     rbx
    jmp     write_two_digits

write_dump_file:
    ; rdi = path, rsi = buffer, rdx = bytes
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    call    sys_openat_wr
    cmp     rax, 0
    jl      .open_fail
    mov     rbx, rax
    mov     edi, eax
    mov     rsi, r12
    mov     rdx, r13
    call    sys_write_all
    test    rax, rax
    jnz     .write_fail
    mov     rdi, rbx
    call    sys_close
    pop     r13
    pop     r12
    pop     rbx
    ret
.open_fail:
    lea     rdi, [rel dump_open]
    jmp     .die
.write_fail:
    mov     rdi, rbx
    call    sys_close
    lea     rdi, [rel dump_write]
.die:
    mov     r12, rdi
    call    str_len
    mov     edx, eax
    mov     edi, 2
    mov     rsi, r12
    call    sys_write_all
    mov     edi, 1
    call    sys_exit_group

; rdi = device row, esi = layer, edx = step, ecx = kind, r8d = stage, r9d = width
dump_residual_row:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15d, ecx
    mov     ebx, r8d
    mov     eax, r9d
    test    eax, eax
    jz      .out
    shl     rax, 2
    mov     r8, rax
    lea     rdi, [rax + DUMP_HEADER]
    sub     rsp, 16
    mov     [rsp], r8
    call    sys_mmap_anon
    mov     r8, [rsp]
    add     rsp, 16
    cmp     rax, -4096
    ja      .mmap_fail
    mov     r9, rax
    mov     [r9 + 4], r13d
    mov     eax, r8d
    shr     eax, 2
    mov     [r9 + 12], eax
    cmp     ebx, 'R'
    je      .router
    mov     dword [r9], DUMP_MAGIC
    mov     dword [r9 + 8], 1
    mov     eax, [rel split_layer]
    mov     [r9 + 16], eax
    mov     [r9 + 20], r14d
    jmp     .copy
.router:
    mov     dword [r9], ROUTER_MAGIC
    mov     [r9 + 8], eax
    mov     [r9 + 16], r14d
.copy:
    push    r9
    push    r8
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    pop     r8
    pop     r9
    lea     rdi, [r9 + DUMP_HEADER]
    mov     rsi, r12
    mov     rdx, r8
    push    r9
    push    r8
    call    cuda_dtoh
    mov     edi, r15d
    mov     esi, r14d
    mov     edx, r13d
    mov     ecx, ebx
    lea     r8, [rel suffix_bin]
    lea     rax, [rel suffix_ids]
    cmp     ebx, 'R'
    cmove   r8, rax
    call    build_dump_path
    pop     r8
    pop     r9
    lea     rdi, [rel dump_path]
    mov     rsi, r9
    lea     rdx, [r8 + DUMP_HEADER]
    push    r9
    push    r8
    call    write_dump_file
    pop     r8
    pop     rdi
    lea     rsi, [r8 + DUMP_HEADER]
    call    sys_munmap
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.mmap_fail:
    lea     rdi, [rel dump_mmap]
    call    str_len
    mov     edx, eax
    mov     edi, 2
    lea     rsi, [rel dump_mmap]
    call    sys_write_all
    mov     edi, 1
    call    sys_exit_group

suffix_bin: db "bin", 0
suffix_ids: db "ids", 0

; Both entry points take (layer, stage, device_base, row_width).
global layer_dump_serial
layer_dump_serial:
    cmp     byte [rel g_layer_dump], 0
    je      .done
    push    rdi
    mov     edi, [rel g_pos_host]
    call    dump_is_watched
    pop     rdi
    test    eax, eax
    jz      .done
    mov     r9d, ecx
    mov     r8d, esi
    mov     esi, edi
    mov     rdi, rdx
    mov     edx, [rel g_pos_host]
    sub     edx, [rel g_layer_dump_origin]
    mov     ecx, 's'
    jmp     dump_residual_row
.done:
    ret

global layer_dump_prefill
layer_dump_prefill:
    cmp     byte [rel g_layer_dump], 0
    je      .done
    mov     eax, [rel g_pf_start_pos]
    cmp     eax, [rel g_layer_dump_origin]
    jb      .done
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13d, esi
    mov     r14, rdx
    mov     r15d, ecx
    xor     ebx, ebx
.row:
    cmp     ebx, [rel g_pf_B]
    jae     .out
    mov     edi, [rel g_pf_start_pos]
    add     edi, ebx
    call    dump_is_watched
    test    eax, eax
    jz      .next
    mov     eax, r15d
    imul    eax, ebx
    lea     rdi, [r14 + rax * 4]
    mov     esi, r12d
    mov     edx, [rel g_pf_start_pos]
    add     edx, ebx
    sub     edx, [rel g_layer_dump_origin]
    mov     ecx, 'b'
    mov     r8d, r13d
    mov     r9d, r15d
    call    dump_residual_row
.next:
    inc     ebx
    jmp     .row
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.done:
    ret
