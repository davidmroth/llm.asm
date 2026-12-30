; Flash Next Q4: even experts on GPU 0, odd experts on GPU 1. The installed
; card owns the residual. Only the current layer's quantized input and the
; helper's output cross devices. No KV or recurrent state changes hands.
%ifdef MODEL_DUAL_GPU
extern cuda_memset_zero_async, cuMemcpyDtoDAsync_v2
extern cuEventCreate, cuEventRecord, cuStreamWaitEvent
extern expert_cache_prepare_host_ids, expert_cache_arm_pair_layers
extern g_exp_local_layers, g_exp_dma_base, pf_installed, memcpy
extern decode_pair_split_routes, decode_pair_bind_cards
extern pair_owner_n, pair_owner_ids, pair_owner_w
extern pair_helper_n, pair_helper_ids, pair_helper_w

section .rodata
pair_create_op: db "decode pair: create completion event", 0
pair_record_op: db "decode pair: record helper completion", 0
pair_wait_op:   db "decode pair: wait for helper", 0
pair_copy_op:   db "decode pair: transfer quantized input", 0

section .bss
alignb 8
pair_events:    resq 2          ; CUDA events must be recorded in their creating context
pair_pending:   resq 1          ; one layer outstanding until decode_pair_merge
pair_helper_y:  resq 1

section .text
decode_pair_switch:
    lea     rdi, [rel peer_rt]
    cmp     dword [rel pf_installed], 0
    je      switch_context
    lea     rdi, [rel g_engine_rt]
    jmp     switch_context

decode_pair_create_event:
    sub     rsp, 8
    mov     eax, [rel pf_installed]
    lea     rdi, [rel pair_events]
    lea     rdi, [rdi + rax * 8]
    mov     esi, 2              ; CU_EVENT_DISABLE_TIMING
    call    cuEventCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel pair_create_op]
    add     rsp, 8
    jmp     cuda_check_or_die

global decode_pair_init
decode_pair_init:
    sub     rsp, 8
    call    decode_pair_create_event
    call    decode_pair_switch
    call    decode_pair_create_event
    add     rsp, 8
    jmp     decode_pair_switch

; Download into the owner's pinned header. The slot-ID area is free until
; the CPU has split the weights. This is the only host fence per layer:
; the preceding merge also orders both cards' old DMA before this read.
decode_pair_read_routes:
    push    rbx
    mov     rbx, [rel g_exp_dma_base]
    lea     rdi, [rbx + DMA_OFF_EXP_IDS]
    mov     rsi, [rel g_d_exp_ids]
    mov     edx, [rel g_cfg_topk]
    shl     edx, 2
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async
    lea     rdi, [rbx + DMA_OFF_SLOT_IDS]
    mov     rsi, [rel g_d_exp_w]
    mov     edx, [rel g_cfg_topk]
    shl     edx, 2
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    mov     edi, [rel g_cfg_topk]
    lea     rsi, [rbx + DMA_OFF_EXP_IDS]
    lea     rdx, [rbx + DMA_OFF_SLOT_IDS]
    call    decode_pair_split_routes
    mov     edi, ebp
    mov     esi, [rel split_layer]
    pop     rbx
    jmp     decode_pair_bind_cards

; rdi = compact IDs, rsi = compact weights, edx = nonzero route count.
; swap_device installs private Q4 decode vectors AND a separate pinned
; header. The helper cannot overwrite the owner's in-flight weights.
decode_pair_run_card:
    push    rbx
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r13, rsi
    mov     r14d, edx
    mov     eax, [rel g_cfg_nlayers]
    cmp     eax, [rel g_exp_local_layers]
    je      .armed
    call    expert_cache_arm_pair_layers
.armed:
    mov     rdi, [rel g_exp_dma_base]
    add     rdi, DMA_OFF_PAIR_W
    mov     rsi, r13
    lea     edx, [r14 * 4]
    call    memcpy
    mov     rsi, rax
    mov     rdi, [rel g_d_exp_w]
    lea     edx, [r14 * 4]
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
    mov     rdi, r12
    mov     esi, ebp
    mov     rdx, rbx
    mov     ecx, r14d
    call    expert_cache_prepare_host_ids
    mov     r13, rax
    mov     edi, r14d
    call    run_routed_experts
    pop     r14
    pop     r13
    pop     rbx
    ret

decode_pair_copy_input:
    sub     rsp, 8
    mov     rcx, [rel g_stream]
    call    cuMemcpyDtoDAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel pair_copy_op]
    add     rsp, 8
    jmp     cuda_check_or_die

; Capture the source before switching. On the upper half of the model
; it is GPU 1, not GPU 0, that just produced the quantized input.
decode_pair_run_helper:
    push    rbx
    push    r14
    push    r15
    mov     r14, [rel g_d_xq]
    mov     r15, [rel g_d_xmeta]
    call    decode_pair_switch
%ifdef MOE_ACCOUNT
    call    moe_collect
%endif
    mov     rdi, [rel g_d_xq]
    mov     rsi, r14
    mov     edx, [rel g_cfg_hidden]
    call    decode_pair_copy_input
    mov     rdi, [rel g_d_xmeta]
    mov     rsi, r15
    mov     edx, [rel g_cfg_hidden]
    shr     edx, 5
    shl     edx, 3
    call    decode_pair_copy_input
    mov     rdi, [rel pair_helper_ids]
    mov     rsi, [rel pair_helper_w]
    mov     edx, [rel pair_helper_n]
    call    decode_pair_run_card
    mov     rax, [rel g_d_y]
    mov     [rel pair_helper_y], rax
    mov     eax, [rel pf_installed]
    lea     rbx, [rel pair_events]
    mov     rdi, [rbx + rax * 8]
    mov     [rel pair_pending], rdi
    mov     rsi, [rel g_stream]
    call    cuEventRecord wrt ..plt
    mov     edi, eax
    lea     rsi, [rel pair_record_op]
    call    cuda_check_or_die
    pop     r15
    pop     r14
    pop     rbx
    jmp     decode_pair_switch

; rdi = layer descriptor, esi = layer index. Queue owner math before
; touching the helper's host pages so its uploads can overlap that math.
global decode_pair_moe
decode_pair_moe:
    push    rbp
    push    r12
    sub     rsp, 8
    mov     r12, rdi
    mov     ebp, esi
    call    decode_pair_read_routes
%ifdef MOE_ACCOUNT
    mov     byte [rel moe_parallel], 1
    call    moe_collect
%endif
    mov     edx, [rel pair_owner_n]
    test    edx, edx
    jz      .empty_owner
    mov     rdi, [rel pair_owner_ids]
    mov     rsi, [rel pair_owner_w]
    call    decode_pair_run_card
    jmp     .helper
.empty_owner:
    mov     rdi, [rel g_d_y]
    mov     esi, [rel g_cfg_hidden]
    shl     esi, 2
    mov     rdx, [rel g_stream]
    call    cuda_memset_zero_async
.helper:
    cmp     dword [rel pair_helper_n], 0
    je      .done
    call    decode_pair_run_helper
.done:
    add     rsp, 8
    pop     r12
    pop     rbp
    ret

; Wait on the owner stream, not on the CPU. A serial or owner-only layer
; must never consume a stale helper result.
global decode_pair_merge
decode_pair_merge:
    mov     rsi, [rel pair_pending]
    test    rsi, rsi
    jz      .done
    sub     rsp, 8
    mov     rdi, [rel g_stream]
    xor     edx, edx
    call    cuStreamWaitEvent wrt ..plt
    mov     edi, eax
    lea     rsi, [rel pair_wait_op]
    call    cuda_check_or_die
    mov     qword [rel pair_pending], 0
    mov     rdi, [rel g_d_y]
    mov     rsi, [rel pair_helper_y]
    mov     edx, [rel g_cfg_hidden]
    add     rsp, 8
    jmp     run_vec_add
.done:
    ret
%endif
