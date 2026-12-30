; Extra residuals and embeddings live only for one four-window grant.
section .bss
alignb 8
wide_residual: resq 2
wide_ple:      resq 1
wide_ple_step: resq 1
wide_peer_step: resq 1

section .text
extern expert_ram_prefetch_layer
extern expert_cache_borrow_windows, expert_cache_return_windows

; The layer-range runner only sees a single layer in layered mode. Start
; bounded readahead here while the other windows still reuse this layer.
prefetch_next_window_layer:
    test    r14d, r14d
    jnz     .done
    cmp     dword [r12 + ST_NWIN], 2
    jbe     .done
    lea     esi, [r13 + 1]
    cmp     esi, [r12 + ST_HI]
    jae     .done
    imul    rdi, rsi, LD_SIZE
    add     rdi, [rel g_layer_descs]
    jmp     expert_ram_prefetch_layer
.done:
    ret

; The two snapshot halves form one contiguous residual and are unused
; during full-window transfers. Use them for H2. Borrow only H3 + both
; embeddings on GPU 0, and H2 + H3 on GPU 1, sized to the actual cuts.
; rdi = third window length, rsi = fourth window length.
borrow_extra_windows:
    push    rbx
    mov     eax, [rel g_cfg_hc_d]
    shl     rax, 2
    mov     ecx, [rel g_cfg_hidden]
    shl     rcx, 2
    mov     rbx, rsi
    imul    rbx, rax
    lea     rdx, [rdi + rsi]
    imul    rax, rdi
    imul    rdi, rcx
    mov     [rel wide_peer_step], rax
    mov     [rel wide_ple_step], rdi
    lea     rsi, [rax + rbx]
    imul    rdx, rcx
    lea     rdi, [rdx + rbx]
    lea     rdx, [rel wide_residual]
    call    expert_cache_borrow_windows
    test    eax, eax
    jz      .out
    add     rbx, [rel wide_residual]
    mov     [rel wide_ple], rbx
.out:
    pop     rbx
    ret

; edi = grant. Preserve the second pair's original DeltaNet cuts, including
; checkpoint and last-token boundaries. Never split a tiny tail to fill a group.
plan_extra_windows:
    cmp     byte [rel g_pf_force_serial], 0
    jne     .done
    cmp     qword [rel g_pf_capacity], PF_MAX_B
    jne     .done
    cmp     byte [rel handoff_ready], 0
    je      .done
    mov     rax, [rel peer_pf]
    cmp     rax, [rel g_d_pf_h]
    je      .done
    mov     ecx, [rel g_pf_capacity]
    sub     edi, ecx
    sub     edi, ecx
    cmp     edi, 64
    jb      .done
    cmp     edi, ecx
    ja      .split
    shr     ecx, 1
.split:
    sub     rsp, 24
    xor     esi, esi
    mov     rdx, rsp
    call    prefill_split_chunk
    test    eax, eax
    jz      .out
    mov     edi, [rsp]
    mov     esi, [rsp + 8]
    call    borrow_extra_windows
    test    eax, eax
    jz      .out
    mov     eax, [rsp]
    mov     [rel pair_span], eax
    mov     eax, [rsp + 8]
    mov     [rel pair_rest], eax
    mov     dword [rel pair_count], PF_WINDOWS
.out:
    add     rsp, 24
.done:
    ret

; Publish only after recording. GPU 1 waits on the host for that specific
; event, so GPU 0 can submit the next window without a stream-wide barrier.
record_window:
    lea     rax, [rel events]
    mov     rdi, [rax + r14*8]
    mov     rsi, [rel g_stream]
    sub     rsp, 8
    call    cuEventRecord wrt ..plt
    mov     edi, eax
    lea     rsi, [rel rec_op]
    add     rsp, 8
    jmp     cuda_check_or_die
