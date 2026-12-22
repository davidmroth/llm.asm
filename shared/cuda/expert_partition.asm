; expert_partition.asm — Split a prefill task list into GPU tiles and rare misses.
; A rare miss is a cache miss whose token count is below the cutoff and
; still fits in the remaining host budget. Hits and hot misses stay on the GPU.
; PART_SHARE asks a long prompt to keep only the light misses on the host.
; A miss used by at least the cutoff stays on the GPU.

bits 64
default rel

%include "expert_partition.inc"

section .bss
alignb 8
rank_order: resd 1024

section .text
global expert_partition
global expert_rank_admit
global expert_count_routes
global expert_accumulate_routes

; void expert_count_routes(int *heat, unsigned nexp, const Tasks *tasks, unsigned count)
; Each tile ends at the group's limit, not the end of the tile. Counting
; the remaining span of every tile would over-weight large groups.
expert_count_routes:
    mov     r8, rdi
    mov     r9d, ecx
    mov     ecx, esi
    xor     eax, eax
    rep     stosd
    mov     rdi, r8
    mov     ecx, r9d

; Same arguments as expert_count_routes, retaining prior windows' counts.
expert_accumulate_routes:
    test    ecx, ecx
    jz      .done
.tile:
    add     rdx, 16
    mov     eax, [rdx]
    cmp     eax, esi
    jae     .next
    mov     r8d, [rdx + 8]
    sub     r8d, [rdx + 4]
    jbe     .next
    cmp     r8d, PART_TILE_TOKENS
    jbe     .add
    mov     r8d, PART_TILE_TOKENS
.add:
    add     [rdi + rax * 4], r8d
.next:
    dec     ecx
    jnz     .tile
.done:
    ret

; RankAdmit: +0 heat i32*, +8 admit u8*, +16 nexp, +20 free slots.
; Marks the hottest experts that still fit. A tie keeps the lower id.
; Does not clear bits the caller already set.
expert_rank_admit:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13d, [r12 + 16]
    mov     r14, [r12]
    mov     r15, [r12 + 8]
    lea     r11, [rel rank_order]
    xor     ecx, ecx
.ids:
    cmp     ecx, r13d
    jge     .sort
    mov     [r11 + rcx * 4], ecx
    inc     ecx
    jmp     .ids
.sort:
    mov     ebx, 1
.outer:
    cmp     ebx, r13d
    jge     .mark
    mov     eax, [r11 + rbx * 4]
    mov     ecx, ebx
.inner:
    test    ecx, ecx
    jz      .place
    mov     edx, [r11 + rcx * 4 - 4]
    mov     r8d, [r14 + rax * 4]
    mov     r9d, [r14 + rdx * 4]
    cmp     r8d, r9d
    ja      .shift
    jne     .place
    cmp     eax, edx
    jb      .shift
    jmp     .place
.shift:
    mov     [r11 + rcx * 4], edx
    dec     ecx
    jmp     .inner
.place:
    mov     [r11 + rcx * 4], eax
    inc     ebx
    jmp     .outer
.mark:
    mov     ebx, [r12 + 20]
    xor     ecx, ecx
.pick:
    cmp     ecx, r13d
    jge     .done
    test    ebx, ebx
    jz      .done
    mov     eax, [r11 + rcx * 4]
    cmp     dword [r14 + rax * 4], 0
    jle     .done
    mov     byte [r15 + rax], 1
    dec     ebx
    inc     ecx
    jmp     .pick
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret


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
    mov     eax, ebx
    call    .eid
    mov     r8d, eax
    mov     ecx, [r12 + PART_LAYER]
    imul    ecx, [r12 + PART_NEXP]
    add     ecx, r8d
    mov     rdx, [r12 + PART_KEYS]
    cmp     dword [rdx + rcx * 4], 0
    jge     .keep_gpu
    mov     rdx, [r12 + PART_ADMIT]
    test    rdx, rdx
    jz      .by_count
    cmp     byte [rdx + r8], 0
    jne     .keep_gpu
    jmp     .take_rare
.by_count:
    mov     eax, [rsp]
    cmp     eax, [r12 + PART_CUTOFF]
    jge     .keep_gpu
.as_rare:
    mov     eax, [r12 + PART_RARE_TOK]
    add     eax, [rsp]
    cmp     eax, [r12 + PART_CAP]
    ja      .keep_gpu
.force_rare:
    mov     r11d, 1
    jmp     .keep_gpu
.take_rare:
    cmp     dword [r12 + PART_SHARE], 0
    je      .force_rare
    mov     eax, [rsp]
    cmp     eax, [r12 + PART_CUTOFF]
    jge     .keep_gpu
    jmp     .force_rare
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
