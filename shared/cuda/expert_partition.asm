; expert_partition.asm — Split a prefill task list into GPU tiles and rare misses.
; A rare miss is a cache miss whose token count is below the cutoff and
; still fits in the remaining host budget. Hits and hot misses stay on the GPU.

bits 64
default rel

%include "expert_partition.inc"

section .text
global expert_partition

; void expert_partition(Partition *p)
; Rewrites p->gpu and p->rare as task buffers (count at +0, records at +16).
expert_partition:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rdi
    mov     dword [r12 + PART_GPU_N], 0
    mov     dword [r12 + PART_RARE_N], 0
    mov     dword [r12 + PART_RARE_TOK], 0
    mov     rax, [r12 + PART_GPU]
    mov     dword [rax], 0
    mov     rax, [r12 + PART_RARE]
    mov     dword [rax], 0
    xor     ebx, ebx
.group:
    cmp     ebx, [r12 + PART_NTILES]
    jge     .done
    mov     r13d, ebx
.next_tile:
    inc     r13d
    cmp     r13d, [r12 + PART_NTILES]
    jge     .grouped
    mov     eax, r13d
    dec     eax
    call    .eid
    mov     r14d, eax
    mov     eax, r13d
    call    .eid
    cmp     eax, r14d
    je      .next_tile
.grouped:
    mov     eax, ebx
    call    .load
    mov     r14d, eax
    mov     r15d, edx
    mov     eax, r15d
    sub     eax, r14d
    mov     [rsp], eax
    xor     r11d, r11d
    cmp     r15d, r14d
    jbe     .keep_gpu
    mov     eax, [rsp]
    cmp     eax, [r12 + PART_CUTOFF]
    jge     .keep_gpu
    mov     eax, [r12 + PART_RARE_TOK]
    add     eax, [rsp]
    cmp     eax, [r12 + PART_CAP]
    ja      .keep_gpu
    mov     eax, ebx
    call    .eid
    mov     ecx, [r12 + PART_LAYER]
    imul    ecx, [r12 + PART_NEXP]
    add     ecx, eax
    mov     rdx, [r12 + PART_KEYS]
    cmp     dword [rdx + rcx * 4], 0
    jge     .keep_gpu
    mov     r11d, 1
.keep_gpu:
    mov     edi, ebx
    mov     esi, r13d
    mov     edx, r11d
    call    .copy_range
    mov     ebx, r13d
    jmp     .group
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; eax = tile -> eax = eid. r12 = partition.
.eid:
    call    .load
    mov     eax, ecx
    ret

; eax = tile -> eax = pos, edx = end, ecx = eid
.load:
    mov     rdx, [r12 + PART_TASKS]
    mov     ecx, eax
    shl     rcx, 4
    add     rdx, rcx
    mov     ecx, [rdx + 16]
    mov     eax, [rdx + 20]
    mov     edx, [rdx + 24]
    ret

; edi = begin, esi = end, edx = rare?. Copies records and updates counts.
.copy_range:
    mov     r8d, esi
    sub     r8d, edi
    jz      .copy_ret
    test    edx, edx
    jz      .to_gpu
    mov     rax, [r12 + PART_RARE]
    mov     r9d, [r12 + PART_RARE_N]
    mov     r10d, PART_RARE_N
    mov     r11d, PART_RARE_TOK
    jmp     .store
.to_gpu:
    mov     rax, [r12 + PART_GPU]
    mov     r9d, [r12 + PART_GPU_N]
    mov     r10d, PART_GPU_N
    xor     r11d, r11d
.store:
    mov     rcx, [r12 + PART_TASKS]
    mov     r15d, edi
.store_one:
    cmp     r15d, esi
    jge     .stored
    mov     rbx, r15
    shl     rbx, 4
    movdqu  xmm0, [rcx + rbx + 16]
    mov     rbx, r9
    shl     rbx, 4
    movdqu  [rax + rbx + 16], xmm0
    inc     r9d
    inc     r15d
    jmp     .store_one
.stored:
    mov     [rax], r9d
    mov     [r12 + r10], r9d
    test    r11d, r11d
    jz      .copy_ret
    mov     eax, [rsp + 8]
    add     [r12 + r11], eax
.copy_ret:
    ret
