; Wide Q4 grants borrow a suffix of each card's contiguous gate-weight
; plane. The other planes keep their original bases and pitches. A slot
; is unavailable in *all* planes while its gate weights are scratch.
; Only called between grants, with card 0 installed and no stage threads.

; rdi = bytes requested. eax = remaining slots, or zero without mutation.
window_slot_limit:
    test    rdi, rdi
    jz      .no
    cmp     dword [rel g_exp_gpu_keep], 0
    je      .no
    cmp     byte [rel g_exp_per_layer], 0
    jne     .no
    cmp     qword [rel g_window_full_slots], 0
    jne     .no
    cmp     qword [rel g_d_cache_gu_wq], 0
    je      .no
    mov     rcx, [rel g_exp_gu_wq_b]
    test    rcx, rcx
    jz      .no
    lea     rax, [rdi - 1]
    xor     edx, edx
    div     rcx
    mov     rcx, [rel g_local_slots]
    sub     rcx, rax
    jbe     .no
    dec     rcx
    ; Retain a whole routed layer plus at least one slot per other layer.
    mov     eax, [rel g_exp_local_layers]
    cmp     eax, [rel g_cfg_nlayers]
    jae     .no
    dec     eax
    add     eax, [rel g_cfg_nexp]
    cmp     rcx, rax
    jb      .no
    mov     eax, ecx
    ret
.no:
    xor     eax, eax
    ret

; edi = first borrowed slot. Preserve all unrelated mappings and heat.
window_detach_slots:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, [rel g_local_slots]
    mov     [rel g_window_full_slots], r12
    mov     [rel g_local_slots], rbx
.next:
    dec     r12
    mov     edi, r12d
    call    slru_unlink
    imul    r13, r12, SLOT_NODE_SIZE
    add     r13, [rel g_slot_nodes]
    mov     edi, [r13]
    mov     dword [r13 + 12], 0
    test    edi, edi
    js      .empty
    mov     rcx, [rel g_exp_key_to_slot]
    mov     dword [rcx + rdi*4], -1
    mov     dword [r13], -1
    call    evict_record_victim
.empty:
    cmp     r12, rbx
    ja      .next
    mov     edi, ebx
    call    slru_recompute_caps
    call    slru_demote_protected_tail
    call    expert_cache_arm_gpu
    imul    rbx, [rel g_exp_gu_wq_b]
    mov     rax, [rel g_d_cache_gu_wq]
    add     rax, rbx
    pop     r13
    pop     r12
    pop     rbx
    ret

; Return empty slots at the eviction end, before any warm victim.
window_restore_slots:
    mov     rax, [rel g_window_full_slots]
    test    rax, rax
    jz      .done
    push    rbx
    mov     rbx, [rel g_local_slots]
    mov     [rel g_local_slots], rax
    mov     qword [rel g_window_full_slots], 0
.next:
    mov     edi, ebx
    call    slru_push_tail_probation
    inc     rbx
    cmp     rbx, [rel g_local_slots]
    jb      .next
    mov     edi, ebx
    call    slru_recompute_caps
    pop     rbx
    jmp     expert_cache_arm_gpu
.done:
    ret

; bool expert_cache_borrow_windows(size_t primary, size_t peer, void *out[2])
; Check both cards before invalidating either. Only CPU metadata is swapped:
; no CUDA calls, device switches or in-flight work inside this transaction.
global expert_cache_borrow_windows
expert_cache_borrow_windows:
    cmp     dword [rel pf_installed], 0
    jne     .no
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    call    window_slot_limit
    test    eax, eax
    jz      .out
    mov     ebx, eax
    call    swap_expert_cache
    mov     rdi, r12
    call    window_slot_limit
    test    eax, eax
    jz      .restore
    mov     edi, eax
    call    window_detach_slots
    mov     [r13 + 8], rax
    call    swap_expert_cache
    mov     edi, ebx
    call    window_detach_slots
    mov     [r13], rax
    mov     eax, 1
    jmp     .out
.restore:
    call    swap_expert_cache
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret
.no:
    xor     eax, eax
    ret

; void expert_cache_return_windows(void)
global expert_cache_return_windows
expert_cache_return_windows:
    sub     rsp, 8
    call    window_restore_slots
    call    swap_expert_cache
    call    window_restore_slots
    add     rsp, 8
    jmp     swap_expert_cache
