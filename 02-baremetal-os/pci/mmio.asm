; Identity-map a physical window as strong-uncacheable 2 MiB pages.
; DMA rings live here too: a write-back line can later overwrite a ring the
; controller has already filled.

bits 64
default rel

section .text

global mmio_map_uc
global dma_claim_uc

extern ranges_overlap
extern pdpt_table
extern _kernel_start
extern _kernel_end
extern g_mod_start
extern g_mod_end
extern g_heap_base
extern g_heap_cur
extern g_heap_end

; rax = physical base, or 0 when the window is not safe to publish.
; rdi = physical address, rsi = length.
mmio_map_uc:
    push    rbx
    push    r12
    push    r13
    push    r14
    test    rdi, rdi
    jz      .fail
    test    rsi, rsi
    jz      .fail
    cmp     rsi, 0x1000000
    ja      .fail
    mov     rbx, rdi
    mov     r14, rdi
    mov     r12, rdi
    add     r12, rsi
    dec     r12
    and     r14, -0x200000
    and     r12, -0x200000
    mov     dword [rel mmio_note], 0xFFFFFFFF
    mov     dword [rel mmio_note + 4], 0xFFFFFFFF
    mov     r13, r14
.check:
    mov     rdi, r13
    call    mmio_page_safe
    test    eax, eax
    jz      .fail
    mov     rdi, r13
    call    mmio_pd_available
    test    eax, eax
    jz      .fail
    cmp     r13, r12
    jae     .commit
    add     r13, 0x200000
    jmp     .check
.commit:
    mov     r13, r14
.write:
    mov     rdi, r13
    call    mmio_install_uc
    test    eax, eax
    jz      .fail
    cmp     r13, r12
    jae     .published
    add     r13, 0x200000
    jmp     .write
.published:
    mov     rax, cr3
    mov     cr3, rax
    wbinvd
    mov     rax, rbx
    jmp     .out
.fail:
    xor     eax, eax
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Carve the first 2 MiB of the heap out as a UC DMA window.
; rax = window base, or 0 when the heap cannot spare it.
dma_claim_uc:
    push    rbx
    push    r12
    push    r13
    mov     r12, [rel g_heap_base]
    mov     r13, [rel g_heap_cur]
    test    r12, r12
    jz      .no
    mov     rax, r12
    add     rax, 0x1FFFFF
    and     rax, -0x200000
    mov     rbx, rax
    lea     rcx, [rax + 0x200000]
    cmp     rcx, [rel g_heap_end]
    jae     .no
    mov     rdx, [rel g_heap_end]
    sub     rdx, rcx
    cmp     rdx, 0x01000000
    jb      .no
    mov     [rel g_heap_base], rcx
    mov     [rel g_heap_cur], rcx
    mov     rdi, rbx
    mov     rsi, 0x200000
    call    mmio_map_uc
    test    rax, rax
    jz      .restore
    mov     rax, rbx
    jmp     .out
.restore:
    mov     [rel g_heap_base], r12
    mov     [rel g_heap_cur], r13
.no:
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; rdi = 2 MiB page. eax = 1 when it does not cover the kernel, model, or heap.
mmio_page_safe:
    push    r12
    push    r13
    cmp     rdi, 0x200000
    jb      .no
    mov     r12, rdi
    lea     r13, [rdi + 0x200000]
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel _kernel_start]
    lea     rcx, [rel _kernel_end]
    call    ranges_overlap
    test    eax, eax
    jnz     .no
    mov     rdx, [rel g_mod_start]
    mov     rcx, [rel g_mod_end]
    cmp     rdx, rcx
    jae     .heap
    mov     rdi, r12
    mov     rsi, r13
    call    ranges_overlap
    test    eax, eax
    jnz     .no
.heap:
    mov     rdx, [rel g_heap_base]
    mov     rcx, [rel g_heap_end]
    cmp     rdx, rcx
    jae     .yes
    mov     rdi, r12
    mov     rsi, r13
    call    ranges_overlap
    test    eax, eax
    jnz     .no
.yes:
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    ret

; rdi = 2 MiB page. eax = 1 when a page directory can accept a 2 MiB leaf.
mmio_pd_available:
    mov     rcx, rdi
    shr     rcx, 30
    cmp     rcx, 512
    jae     .no
    lea     rdx, [rel pdpt_table]
    mov     rax, [rdx + rcx * 8]
    test    al, 1
    jz      .missing
    test    al, 0x80
    jnz     .no
    mov     eax, 1
    ret
.missing:
    mov     eax, [rel mmio_note]
    cmp     eax, ecx
    je      .yes
    cmp     eax, 0xFFFFFFFF
    jne     .second
    mov     [rel mmio_note], ecx
    jmp     .yes
.second:
    mov     eax, [rel mmio_note + 4]
    cmp     eax, ecx
    je      .yes
    cmp     eax, 0xFFFFFFFF
    jne     .no
    mov     [rel mmio_note + 4], ecx
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; rdi = 2 MiB page. Publish it UC. eax = 1 on success.
mmio_install_uc:
    push    rbx
    push    r12
    mov     r12, rdi
    mov     rcx, rdi
    shr     rcx, 30
    call    mmio_prepare_pd
    test    eax, eax
    jz      .no
    mov     rax, r12
    shr     rax, 21
    and     eax, 511
    mov     r8, [rbx + rax * 8]
    test    r8b, 1
    jz      .leaf
    test    r8b, 0x80
    jz      .no
.leaf:
    mov     rdx, r12
    or      rdx, 0x9B
    mov     [rbx + rax * 8], rdx
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r12
    pop     rbx
    ret

; ecx = PDPT index. rbx = page directory. eax = 1, or 0 when no spare remains.
mmio_prepare_pd:
    lea     rdx, [rel pdpt_table]
    mov     rax, [rdx + rcx * 8]
    test    al, 1
    jz      .alloc
    test    al, 0x80
    jnz     .no
    and     rax, -4096
    mov     rbx, rax
    mov     eax, 1
    ret
.alloc:
    mov     eax, [rel mmio_pd_used]
    cmp     eax, 2
    jae     .no
    lea     rbx, [rel mmio_pd]
    shl     rax, 12
    add     rbx, rax
    inc     dword [rel mmio_pd_used]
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
    mov     [rdx + rcx * 8], rax
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

section .bss
alignb 8
mmio_note:      resd 2
mmio_pd_used:   resd 1

alignb 4096
mmio_pd:        resb 2 * 4096
