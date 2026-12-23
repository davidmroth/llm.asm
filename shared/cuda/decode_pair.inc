; ============================================================================
; decode_pair.inc — Both cards compute one written token's routed experts
; Included inside shared/cuda/engine.asm after the dispatch helpers.
; ============================================================================

%ifdef MODEL_DUAL_GPU
extern cuda_alloc, cuda_memset_zero_async, cuda_host_alloc
extern cuda_dtoh_async, cuda_htod_async, cuda_stream_sync
extern expert_cache_prepare_host_ids
extern memcpy
extern decode_pair_split_routes
extern pair_all_ids, pair_all_w
extern pair_ids0, pair_w0, pair_n0
extern pair_ids1, pair_w1, pair_n1

section .bss
alignb 8
pair_y0:            resq 1
pair_act0:          resq 1
pair_xq0:           resq 1
pair_xmeta0:        resq 1
pair_wdev0:         resq 1
pair_y1:            resq 1
pair_act1:          resq 1
pair_xq1:           resq 1
pair_xmeta1:        resq 1
pair_wdev1:         resq 1
pair_layer:         resd 1
pair_owner_n:       resd 1
pair_helper_n:      resd 1
alignb 8
pair_helper_y:      resq 1
pair_route_dma:     resq 1
pair_owner_ids:     resq 1
pair_owner_w:       resq 1
section .text

; Allocate one card's private expert scratch.
decode_pair_alloc_card:
    push    rbx
    mov     rbx, rdi
    mov     eax, [rel g_cfg_hidden]
    shl     rax, 2
    mov     rdi, rax
    call    cuda_alloc
    mov     [rbx], rax
    mov     eax, [rel g_cfg_topk]
    imul    eax, [rel g_cfg_moe_inter]
    mov     rdi, rax
    shl     rdi, 2
    call    cuda_alloc
    mov     [rbx + 8], rax
    mov     eax, [rel g_cfg_topk]
    imul    eax, [rel g_cfg_moe_inter]
    mov     rdi, rax
    call    cuda_alloc
    mov     [rbx + 16], rax
    mov     eax, [rel g_cfg_topk]
    imul    eax, [rel g_cfg_moe_inter]
    shr     eax, 5
    shl     rax, 3
    mov     rdi, rax
    call    cuda_alloc
    mov     [rbx + 24], rax
    mov     eax, [rel g_cfg_topk]
    shl     rax, 2
    mov     rdi, rax
    call    cuda_alloc
    mov     [rbx + 32], rax
    pop     rbx
    ret

global decode_pair_init
decode_pair_init:
    sub     rsp, 8
    mov     edi, 256
    call    cuda_host_alloc
    mov     [rel pair_route_dma], rax
    lea     rdi, [rel pair_y0]
    call    decode_pair_alloc_card
    lea     rdi, [rel peer_rt]
    call    switch_device
    lea     rdi, [rel pair_y1]
    call    decode_pair_alloc_card
    lea     rdi, [rel g_engine_rt]
    call    switch_device
    add     rsp, 8
    ret

; Copy compacted router weights into the pinned DMA header, then upload.
decode_pair_stage_weights:
    push    rsi
    push    rdx
    push    rcx
    push    r8
    sub     rsp, 8
    mov     rdi, [rel pair_route_dma]
    add     rdi, 64
    mov     rsi, r8
    mov     edx, ecx
    shl     rdx, 2
    call    memcpy
    add     rsp, 8
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    ret

; rdi = ld, esi = layer, rdx = host ids, ecx = count, r8 = host weights,
; r9 = device weights
decode_pair_prepare_card:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r8
    push    r9
    sub     rsp, 8              ; 6 pushes leave the stack misaligned
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13, rdx
    mov     r14d, ecx
    mov     ecx, r14d
    call    decode_pair_stage_weights
    mov     rdi, [rsp + 8]
    mov     rsi, [rel pair_route_dma]
    add     rsi, 64
    mov     edx, r14d
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    mov     rdi, rbx
    mov     esi, r12d
    mov     rdx, r13
    mov     ecx, r14d
    call    expert_cache_prepare_host_ids
    add     rsp, 8
    pop     r9
    pop     r8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; r12 = ld, r13 = slot ids, r14d = count, r15 = moe_act, rbx = moe_xq,
; rbp = moe_xmeta, r8 = y, r9 = weights
decode_pair_launch_card:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbx
    push    rbp
    sub     rsp, 24
    mov     [rsp], r8
    mov     [rsp + 8], r9

    mov     rdi, r12
    call    expert_cache_gate_up_ptrs
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     rax, [rel g_d_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], r13
    mov     [rel g_kargs + 40], r15
    mov     eax, [rel g_cfg_moe_inter]
    mov     [rel g_kargs + 48], eax
    mov     ecx, [rel g_cfg_hidden]
    shr     ecx, 5
    mov     [rel g_kargs + 56], ecx
    mov     rdi, [rel fn_moe_gu]
    lea     esi, [eax + 3]
    shr     esi, 2
    mov     edx, r14d
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 8
    call    dispatch_kernel

    mov     rdi, r15
    mov     rsi, rbx
    mov     rdx, rbp
    mov     ecx, r14d
    imul    ecx, [rel g_cfg_moe_inter]
    shr     ecx, 5
    call    run_quant_q8

    mov     rdi, r12
    call    expert_cache_down_ptrs
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     [rel g_kargs + 16], rbx
    mov     [rel g_kargs + 24], rbp
    mov     [rel g_kargs + 32], r13
    mov     rax, [rsp + 8]
    mov     [rel g_kargs + 40], rax
    mov     rax, [rsp]
    mov     [rel g_kargs + 48], rax
    mov     [rel g_kargs + 56], r14d
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 64], eax
    mov     ecx, [rel g_cfg_moe_inter]
    shr     ecx, 5
    mov     [rel g_kargs + 72], ecx
    mov     rdi, [rel fn_moe_down]
    lea     esi, [eax + 3]
    shr     esi, 2
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 10
    call    dispatch_kernel

    add     rsp, 24
    pop     rbp
    pop     rbx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

decode_pair_zero_y:
    mov     rdi, [rel g_d_y]
    mov     eax, [rel g_cfg_hidden]
    shl     rax, 2
    mov     rsi, rax
    mov     rdx, [rel g_stream]
    jmp     cuda_memset_zero_async

decode_pair_add_helper:
    mov     rdi, [rel g_d_y]
    mov     rsi, rax
    mov     edx, [rel g_cfg_hidden]
    jmp     run_vec_add

; rdi = layer desc, esi = layer index
global decode_pair_moe
decode_pair_moe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     r12, rdi
    mov     [rel pair_layer], esi

    mov     rdi, [rel pair_route_dma]
    mov     rsi, [rel g_d_exp_ids]
    mov     edx, [rel g_cfg_topk]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async
    mov     rdi, [rel pair_route_dma]
    add     rdi, 64
    mov     rsi, [rel g_d_exp_w]
    mov     edx, [rel g_cfg_topk]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    lea     rdi, [rel pair_all_ids]
    mov     rsi, [rel pair_route_dma]
    mov     edx, [rel g_cfg_topk]
    shl     rdx, 2
    call    memcpy
    lea     rdi, [rel pair_all_w]
    mov     rsi, [rel pair_route_dma]
    add     rsi, 64
    mov     edx, [rel g_cfg_topk]
    shl     rdx, 2
    call    memcpy

    mov     edi, [rel g_cfg_topk]
    call    decode_pair_split_routes
    ; Temporary: keep every expert on the layer owner.
    mov     ecx, [rel g_cfg_topk]
    xor     eax, eax
    lea     rsi, [rel pair_all_ids]
    lea     r8, [rel pair_all_w]
    mov     edx, [rel pair_layer]
    cmp     edx, [rel split_layer]
    jb      .copy_owner0
    mov     [rel pair_n1], ecx
    mov     dword [rel pair_n0], 0
    lea     rdi, [rel pair_ids1]
    lea     r9, [rel pair_w1]
    jmp     .copy_all
.copy_owner0:
    mov     [rel pair_n0], ecx
    mov     dword [rel pair_n1], 0
    lea     rdi, [rel pair_ids0]
    lea     r9, [rel pair_w0]
.copy_all:
    cmp     eax, ecx
    jge     .copied_all
    mov     edx, [rsi + rax * 4]
    mov     [rdi + rax * 4], edx
    mov     edx, [r8 + rax * 4]
    mov     [r9 + rax * 4], edx
    inc     eax
    jmp     .copy_all
.copied_all:
    mov     eax, [rel pair_layer]
    cmp     eax, [rel split_layer]
    jb      .owner_gpu0
    mov     eax, [rel pair_n1]
    mov     [rel pair_owner_n], eax
    mov     dword [rel pair_helper_n], 0
    lea     rax, [rel pair_ids1]
    mov     [rel pair_owner_ids], rax
    lea     rax, [rel pair_w1]
    mov     [rel pair_owner_w], rax
    jmp     .have_counts
.owner_gpu0:
    mov     eax, [rel pair_n0]
    mov     [rel pair_owner_n], eax
    mov     dword [rel pair_helper_n], 0
    lea     rax, [rel pair_ids0]
    mov     [rel pair_owner_ids], rax
    lea     rax, [rel pair_w0]
    mov     [rel pair_owner_w], rax
.have_counts:

%ifdef MOE_ACCOUNT
    mov     rdi, [rel g_stream]
    mov     esi, MoeCard.math_ns
    call    moe_gpu_start
%endif

    cmp     dword [rel pair_owner_n], 0
    jne     .owner_work
    call    decode_pair_zero_y
    jmp     .helper
.owner_work:
    mov     rdx, [rel pair_owner_ids]
    mov     r8, [rel pair_owner_w]
.owner_prep:
    mov     rdi, r12
    mov     esi, [rel pair_layer]
    mov     ecx, [rel pair_owner_n]
    mov     r9, [rel g_d_exp_w]
    call    decode_pair_prepare_card
    mov     r13, rax
    mov     r14d, [rel pair_owner_n]
    mov     r15, [rel g_d_moe_act]
    mov     rbx, [rel g_d_moe_xq]
    mov     rbp, [rel g_d_moe_xmeta]
    mov     r8, [rel g_d_y]
    mov     r9, [rel g_d_exp_w]
    call    decode_pair_launch_card

.helper:
    cmp     dword [rel pair_helper_n], 0
    je      .join
    mov     eax, [rel pair_layer]
    cmp     eax, [rel split_layer]
    jb      .to_gpu1
    lea     rdi, [rel g_engine_rt]
    call    switch_context
    lea     rdx, [rel pair_ids0]
    lea     r8, [rel pair_w0]
    mov     r9, [rel pair_wdev0]
    mov     r15, [rel pair_act0]
    mov     rbx, [rel pair_xq0]
    mov     rbp, [rel pair_xmeta0]
    mov     rax, [rel pair_y0]
    jmp     .helper_run
.to_gpu1:
    lea     rdi, [rel peer_rt]
    call    switch_context
    lea     rdx, [rel pair_ids1]
    lea     r8, [rel pair_w1]
    mov     r9, [rel pair_wdev1]
    mov     r15, [rel pair_act1]
    mov     rbx, [rel pair_xq1]
    mov     rbp, [rel pair_xmeta1]
    mov     rax, [rel pair_y1]
.helper_run:
    mov     [rel pair_helper_y], rax
    mov     rdi, r12
    mov     esi, [rel pair_layer]
    mov     ecx, [rel pair_helper_n]
    call    decode_pair_prepare_card
    mov     r13, rax
    mov     r14d, [rel pair_helper_n]
    mov     r8, [rel pair_helper_y]
    mov     eax, [rel pair_layer]
    cmp     eax, [rel split_layer]
    jb      .helper_w1
    mov     r9, [rel pair_wdev0]
    jmp     .helper_launch
.helper_w1:
    mov     r9, [rel pair_wdev1]
.helper_launch:
    call    decode_pair_launch_card
    mov     eax, [rel pair_layer]
    cmp     eax, [rel split_layer]
    jb      .back_from_gpu1
    lea     rdi, [rel peer_rt]
    call    switch_context
    jmp     .join
.back_from_gpu1:
    lea     rdi, [rel g_engine_rt]
    call    switch_context

.join:
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    cmp     dword [rel pair_helper_n], 0
    je      .done
    mov     rdi, [rel peer_stream]
    call    cuda_stream_sync
    mov     eax, [rel pair_layer]
    cmp     eax, [rel split_layer]
    jb      .add_y1
    mov     rax, [rel pair_y0]
    jmp     .add
.add_y1:
    mov     rax, [rel pair_y1]
.add:
    call    decode_pair_add_helper
.done:
%ifdef MOE_ACCOUNT
    mov     rdi, [rel g_stream]
    call    moe_gpu_end
%endif
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif
