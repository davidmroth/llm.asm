; ============================================================================
; engine_decode.inc — Single-Token CUDA Graph Recorder & Zero-Sync Decode Step
; Included inside shared/cuda/engine.asm (.text section).
; ============================================================================

; r12 = layer descriptor, ebp = layer index, r13 = device slots, edi = count.
; Serial and paired launches use the same kernels and installed-card scratch.
run_routed_experts:
    push    r14
    mov     r14d, edi
%ifdef MOE_ACCOUNT
    mov     rdi, [rel g_stream]
    mov     esi, MoeCard.math_ns
    call    moe_gpu_start
%endif
    call    decode_gate_up
    mov     rdi, [rel g_d_moe_act]
    mov     rsi, [rel g_d_moe_xq]
    mov     rdx, [rel g_d_moe_xmeta]
    mov     ecx, r14d
    imul    ecx, [rel g_cfg_moe_inter]
    shr     ecx, 5
    call    run_quant_q8
    call    decode_weighted_down
%ifdef MOE_ACCOUNT
    mov     rdi, [rel g_stream]
    call    moe_gpu_end
%endif
    pop     r14
    ret

decode_gate_up:
    sub     rsp, 8
%ifdef MODEL_Q2_GGUF
    cmp     dword [rel g_expert_cache_mode], EXPERT_Q2_RESIDENT
    jne     .standard
    mov     edi, ebp
    call    q2_layer_base
    xor     ecx, ecx            ; null scale plane selects inline Q2 blocks
    jmp     .pointers
.standard:
%endif
    mov     rdi, r12
    call    expert_cache_gate_up_ptrs
.pointers:
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     rax, [rel g_d_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], r13
    mov     rax, [rel g_d_moe_act]
    mov     [rel g_kargs + 40], rax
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
    add     rsp, 8
    jmp     dispatch_kernel

decode_weighted_down:
    sub     rsp, 8
%ifdef MODEL_Q2_GGUF
    cmp     dword [rel g_expert_cache_mode], EXPERT_Q2_RESIDENT
    jne     .standard
    mov     edi, ebp
    call    q2_layer_base
    add     rax, 2 * Q2_PLANE_BYTES
    xor     ecx, ecx
    jmp     .pointers
.standard:
%endif
    mov     rdi, r12
    call    expert_cache_down_ptrs
.pointers:
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     rax, [rel g_d_moe_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_moe_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], r13
    mov     rax, [rel g_d_exp_w]
    mov     [rel g_kargs + 40], rax
    mov     rax, [rel g_d_y]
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
    add     rsp, 8
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; void record_forward_pass(uint32 with_lm_head)
; Records all hybrid MoE layers (and optional final_hc + lm_head + argmax)
; onto g_stream for CUDA Graph capture. Zero host/device syncs.
; ----------------------------------------------------------------------------
%ifdef MODEL_Q2_GGUF
extern peer_decode, cuMemcpyDtoDAsync_v2
%macro COPY_RESIDUAL 2
    mov     rdi, [rel %1]
    mov     rsi, [rel %2]
    mov     edx, [rel g_cfg_hc_d]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuMemcpyDtoDAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel peer_copy_label]
    call    cuda_check_or_die
%endmacro
peer_copy_label: db "decode residual transfer", 0
%endif
record_forward_pass:
record_qwen4_pass:
%ifdef EXPERT_LOOKAHEAD
    xor     esi, esi
record_exact_pass:               ; rsi = stack-owned row bindings, no head
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     [rsp + 0], edi      ; with_lm_head
%ifdef EXPERT_LOOKAHEAD
    mov     [rsp + 24], rsi
%endif
    extern expert_ram_begin_decode
    call    expert_ram_begin_decode
    mov     qword [rsp + 8], 0  ; lin_idx
    mov     qword [rsp + 16], 0 ; full_idx

    ; Layer loop: L = 0 .. n_layers - 1
    xor     ebp, ebp            ; L = 0
.layer_lp:
    cmp     ebp, [rel g_cfg_nlayers]
    jge     .final_head
    mov     edi, ebp
    call    cuda_note_layer
%ifdef MODEL_Q2_GGUF
    cmp     byte [rel q2_capturing], 0
    je      .normal_device
    cmp     ebp, [rel split_layer]
    jne     .device_ready
    mov     rdi, [rel g_stream]
    call    cuda_graph_end_instantiate
    mov     [rel g_graph_decode], rax
    lea     rdi, [rel peer_rt]
    call    switch_device
    mov     rdi, [rel g_stream]
    call    cuda_graph_begin
    COPY_RESIDUAL g_d_h, peer_decode
    jmp     .device_ready
.normal_device:
%endif
    SELECT_LAYER_DEVICE
.device_ready:

    ; r12 = &layer_descs[L]
    mov     eax, ebp
    imul    rax, LD_SIZE
    add     rax, [rel g_layer_descs]
    mov     r12, rax
    ; Start RAM readahead for this layer's likely experts while attention runs.
    extern expert_ram_prefetch_layer
    DT_ENTER DT_READAHEAD
    mov     rdi, r12
    mov     esi, ebp
    call    expert_ram_prefetch_layer
    DT_ENTER DT_LAUNCH

%ifdef EXPERT_LOOKAHEAD
    mov     dword [rsp + 4], 0
.row:
    mov     rdi, [rsp + 24]
    test    rdi, rdi
    jz      .bound
    mov     esi, [rsp + 4]
    call    exact_bind_row
    mov     eax, [rel g_pf_start_pos]
    add     eax, [rsp + 4]
    mov     [rel g_pos_host], eax
.bound:
%endif
    ; --- 3a. PLE Layer (only on ple_layer_idx) ---
    cmp     dword [r12 + LD_HAS_PLE], 0
    je      .do_attn_hc
    cmp     qword [rel g_ple_base], 0
    je      .do_attn_hc

    ; r13 = host pointer to PLE_GPU_DESC inside mmap'd file
    TAIL_SLAB sub
    mov     rax, [rel g_model_base]
    add     rax, [rax + Q4H_OFF_GPU_SLAB]
    add     rax, [rel g_off_ple_gpu]
    mov     r13, rax

    ; key_proj: d_ple_k = key_proj(d_ple_emb) [hc_d, D]
    mov     rdi, [r13 + PLE_GPU_KEY_WQ]
    mov     rsi, [r13 + PLE_GPU_KEY_WS]
    mov     rdx, [rel g_d_ple_emb]
    mov     rcx, [rel g_d_ple_k]
    mov     r8d, [rel g_cfg_hc_d]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4

    ; value_proj: d_ple_v = value_proj(d_ple_emb) [D, D] (reuses quantized d_ple_emb)
    mov     rdi, [r13 + PLE_GPU_VAL_WQ]
    mov     rsi, [r13 + PLE_GPU_VAL_WS]
    mov     rcx, [rel g_d_ple_v]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4_preq

    ; norm_key & norm_query
    mov     rdi, [rel g_d_ple_k]
    mov     rsi, [r13 + PLE_GPU_NORM_KEY]
    mov     rdx, [rel g_d_ple_kn]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm

    mov     rdi, [rel g_d_h]
    mov     rsi, [r13 + PLE_GPU_NORM_Q]
    mov     rdx, [rel g_d_ple_qn]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm

    ; ple_gate_step -> g_d_ple_gated
    mov     rax, [rel g_d_ple_kn]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_ple_qn]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_ple_v]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_ple_gated]
    mov     [rel g_kargs + 24], rax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 32], eax
    mov     rdi, [rel fn_ple_gate]
    mov     esi, [rel g_cfg_hc]
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 5
    call    dispatch_kernel

    ; norm_conv -> g_d_ple_gnorm
    mov     rdi, [rel g_d_ple_gated]
    mov     rsi, [r13 + PLE_GPU_NORM_CONV]
    mov     rdx, [rel g_d_ple_gnorm]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm

    ; conv1d_silu_step(dil=3) -> g_d_ple_cout
    mov     rax, [rel g_d_ple_gnorm]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_ple_cstate]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r13 + PLE_GPU_CONV1D]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_ple_cout]
    mov     [rel g_kargs + 24], rax
    mov     eax, [rel g_cfg_hc_d]
    mov     [rel g_kargs + 32], eax
    mov     ecx, [rel g_cfg_ple_convk]
    mov     [rel g_kargs + 40], ecx
    mov     ecx, [rel g_cfg_ple_dil]
    mov     [rel g_kargs + 48], ecx
    mov     rdi, [rel fn_conv1d]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 7
    call    dispatch_kernel

    ; g_d_h += g_d_ple_gated + g_d_ple_cout
    mov     rax, [rel g_d_h]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_ple_gated]
    mov     [rel g_kargs + 8], rax
    mov     eax, [rel g_cfg_hc_d]
    mov     [rel g_kargs + 16], eax
    mov     rdi, [rel fn_vec_add]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 3
    call    dispatch_kernel

    mov     rax, [rel g_d_h]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_ple_cout]
    mov     [rel g_kargs + 8], rax
    mov     eax, [rel g_cfg_hc_d]
    mov     [rel g_kargs + 16], eax
    mov     rdi, [rel fn_vec_add]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 3
    call    dispatch_kernel

   TAIL_SLAB add
.do_attn_hc:
%ifdef MOE_ACCOUNT
    ; Sampled spans include the hyper-connection mixing around each block.
    cmp     dword [r12 + LD_LAYER_TYPE], LAYER_FULL_ATTN
    je      .time_full_attn
    DT_GPU_BEGIN DT_GPU_LINEAR
    jmp     .attn_timed
.time_full_attn:
    DT_GPU_BEGIN DT_GPU_FULL
.attn_timed:
%endif
    TRACE_LAYER serial, 'I', g_d_h, [rel g_cfg_hc_d]
    ; --- 3b. Attention Hyper-Connection ---
    mov     rdi, [r12 + LD_AHC_NORM]
    mov     rsi, [r12 + LD_AHC_DOWN_WQ]
    mov     rdx, [r12 + LD_AHC_DOWN_WS]
    mov     rcx, [r12 + LD_AHC_UP_WQ]
    mov     r8,  [r12 + LD_AHC_UP_WS]
    mov     r9,  [r12 + LD_AHC_INJECT]
    call    run_hc_mix
    TRACE_LAYER serial, 'N', g_d_x, [rel g_cfg_hidden]

    cmp     dword [r12 + LD_LAYER_TYPE], LAYER_FULL_ATTN
    je      .do_full_attn

    ; --- 3c-1. Linear Attention (Gated DeltaNet) ---
    mov     eax, [rel g_cfg_linkh]
    imul    eax, [rel g_cfg_linhd]
    shl     eax, 1
    mov     ecx, [rel g_cfg_linvh]
    imul    ecx, [rel g_cfg_linhd]
    add     eax, ecx
    mov     r14d, eax           ; qkv_dim
    mov     r15d, ecx           ; v_dim

    ; in_proj_qkv, in_proj_z, in_proj_a, in_proj_b
    mov     rdi, [r12 + LD_ATTN_A0_WQ]
    mov     rsi, [r12 + LD_ATTN_A0_WS]
    mov     rdx, [rel g_d_x]
    mov     rcx, [rel g_d_qkv]
    mov     r8d, r14d
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4

    mov     rdi, [r12 + LD_ATTN_A1_WQ]
    mov     rsi, [r12 + LD_ATTN_A1_WS]
    mov     rcx, [rel g_d_z]
    mov     r8d, r15d
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4_preq

    mov     rdi, [r12 + LD_ATTN_A3]
    mov     rsi, [rel g_d_x]
    mov     rdx, [rel g_d_a]
    mov     ecx, [rel g_cfg_linvh]
    mov     r8d, [rel g_cfg_hidden]
    call    run_gemv_f32

    mov     rdi, [r12 + LD_ATTN_A4]
    mov     rsi, [rel g_d_x]
    mov     rdx, [rel g_d_b]
    mov     ecx, [rel g_cfg_linvh]
    mov     r8d, [rel g_cfg_hidden]
    call    run_gemv_f32

    TRACE_LAYER serial, 'Q', g_d_qkv, r14d
    TRACE_LAYER serial, 'Z', g_d_z, r15d
    TRACE_LAYER serial, 'U', g_d_a, [rel g_cfg_linvh]
    TRACE_LAYER serial, 'V', g_d_b, [rel g_cfg_linvh]
    ; conv1d_silu_step(dil=1)
    mov     rax, [rel g_d_qkv]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rsp + 8]      ; lin_idx
    imul    rax, [rel g_lin_cstate_stride]
    add     rax, [rel g_d_lin_cstates]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r12 + LD_ATTN_A5]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_qkv_conv]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], r14d
    mov     eax, [rel g_cfg_convk]
    mov     [rel g_kargs + 40], eax
    mov     dword [rel g_kargs + 48], 1
    mov     rdi, [rel fn_conv1d]
    lea     esi, [r14d + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 7
    call    dispatch_kernel

    TRACE_LAYER serial, 'C', g_d_qkv_conv, r14d
    ; deltanet_step -> g_d_attn_out
    mov     rax, [rel g_d_qkv_conv]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_a]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_b]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r12 + LD_ATTN_A6]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r12 + LD_ATTN_A7]
    mov     [rel g_kargs + 32], rax
    mov     rax, [rsp + 8]      ; lin_idx
    imul    rax, [rel g_lin_ssm_stride]
    add     rax, [rel g_d_lin_ssm]
    mov     [rel g_kargs + 40], rax
    mov     rax, [rel g_d_attn_out]
    mov     [rel g_kargs + 48], rax
    mov     eax, [rel g_cfg_linkh]
    mov     [rel g_kargs + 56], eax
    mov     eax, [rel g_cfg_linvh]
    mov     [rel g_kargs + 64], eax
    mov     eax, [rel g_cfg_linhd]
    mov     [rel g_kargs + 72], eax
    mov     rdi, [rel fn_deltanet]
    mov     esi, [rel g_cfg_linvh]
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 1
    mov     r9d, 10
    call    dispatch_kernel

    ; rmsnorm_gated_sigmoid(g_d_attn_out, g_d_z, norm, g_d_attn_out)
    TRACE_LAYER serial, 'D', g_d_attn_out, r15d
    mov     rax, [rel g_d_attn_out]
    mov     [rel g_kargs + 0], rax
    mov     rcx, [rel g_d_z]
    mov     [rel g_kargs + 8], rcx
    mov     rcx, [rel g_d_slab]
    add     rcx, [r12 + LD_ATTN_A8]
    mov     [rel g_kargs + 16], rcx
    mov     [rel g_kargs + 24], rax
    mov     eax, [rel g_cfg_linhd]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 40], eax
    mov     rdi, [rel fn_rmsnorm_gated]
    mov     esi, [rel g_cfg_linvh]
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 1
    mov     r9d, 6
    call    dispatch_kernel

    ; out_proj -> g_d_y
    mov     rdi, [r12 + LD_ATTN_A2_WQ]
    mov     rsi, [r12 + LD_ATTN_A2_WS]
    mov     rdx, [rel g_d_attn_out]
    mov     rcx, [rel g_d_y]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, r15d
    call    run_gemv_q4
    inc     qword [rsp + 8]     ; lin_idx++
    jmp     .attn_inject

.do_full_attn:
    ; --- 3c-2. Full GQA Attention + Q4_0 KV-Cache + QSA Sparse Indexer ---
    mov     r14d, [rel g_cfg_nheads]
    imul    r14d, [rel g_cfg_head_dim] ; q_dim
    mov     r15d, [rel g_cfg_nkvh]
    imul    r15d, [rel g_cfg_head_dim] ; kv_dim

    ; q_proj [2*q_dim, hidden], k_proj [kv_dim, hidden], v_proj [kv_dim, hidden]
    mov     rdi, [r12 + LD_ATTN_A0_WQ]
    mov     rsi, [r12 + LD_ATTN_A0_WS]
    mov     rdx, [rel g_d_x]
    mov     rcx, [rel g_d_qg]
    lea     r8d, [r14d * 2]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4

    mov     rdi, [r12 + LD_ATTN_A1_WQ]
    mov     rsi, [r12 + LD_ATTN_A1_WS]
    mov     rcx, [rel g_d_k]
    mov     r8d, r15d
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4_preq

    mov     rdi, [r12 + LD_ATTN_A2_WQ]
    mov     rsi, [r12 + LD_ATTN_A2_WS]
    mov     rcx, [rel g_d_v]
    mov     r8d, r15d
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4_preq

    ; Optional QSA Sparse Indexer (reuses pre-quantized g_d_x in g_d_xq/g_d_xmeta)
    cmp     dword [rel g_cfg_idx_hd], 0
    je      .skip_qsa_idx
    cmp     qword [r12 + LD_ATTN_A7], 0
    je      .skip_qsa_idx

    mov     rax, [rel g_model_base]
    add     rax, [rax + Q4H_OFF_GPU_SLAB]
    add     rax, [r12 + LD_ATTN_A7]
    mov     r13, rax            ; host ptr to QSA_IDX_DESC

    mov     rdi, [r13 + QSA_IDX_QK_WQ]
    mov     rsi, [r13 + QSA_IDX_QK_WS]
    mov     rcx, [rel g_d_idx_qk]
    mov     r8d, [rel g_cfg_idx_nh]
    add     r8d, [rel g_cfg_idx_kvh]
    imul    r8d, [rel g_cfg_idx_hd]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4_preq

    ; qsa_indexer_prep
    mov     rax, [rel g_d_idx_qk]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [r13 + QSA_IDX_Q_LN]
    add     rcx, [r13 + QSA_IDX_K_LN]
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 16], rcx
    mov     rax, [rel g_d_idx_q]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rsp + 16]     ; full_idx
    imul    rax, [rel g_idx_tail_stride]
    add     rax, [rel g_d_idx_tails]
    mov     [rel g_kargs + 32], rax
    mov     rax, [rsp + 16]     ; full_idx
    imul    rax, [rel g_idx_k_layer_stride]
    add     rax, [rel g_d_idx_k_caches]
    mov     [rel g_kargs + 40], rax
    mov     rax, [rel g_d_pos]
    mov     [rel g_kargs + 48], rax
    mov     eax, [rel g_cfg_idx_nh]
    mov     [rel g_kargs + 56], eax
    mov     eax, [rel g_cfg_idx_hd]
    mov     [rel g_kargs + 64], eax
    mov     eax, [rel g_cfg_rope_dim]
    mov     [rel g_kargs + 72], eax
    mov     eax, [rel g_cfg_rope_theta]
    mov     [rel g_kargs + 80], eax
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 88], eax
    mov     rax, [rel g_d_mrope]
    mov     [rel g_kargs + 96], rax
    mov     rdi, [rel fn_qsa_prep]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 1
    mov     r9d, 13
    call    dispatch_kernel

    ; qsa_score_groups
    mov     rax, [rel g_d_idx_q]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rsp + 16]
    imul    rax, [rel g_idx_k_layer_stride]
    add     rax, [rel g_d_idx_k_caches]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_idx_scores]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pos]
    mov     [rel g_kargs + 24], rax
    mov     eax, [rel g_cfg_idx_nh]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_cfg_idx_hd]
    mov     [rel g_kargs + 40], eax
    mov     eax, [rel g_cfg_idx_gbudget]
    mov     [rel g_kargs + 48], eax
    mov     rdi, [rel fn_qsa_score]
    mov     esi, 256
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 7
    call    dispatch_kernel

    ; qsa_topk_groups
    mov     rax, [rel g_d_idx_scores]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_idx_topk_groups]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pos]
    mov     [rel g_kargs + 16], rax
    mov     eax, [rel g_cfg_idx_gbudget]
    mov     [rel g_kargs + 24], eax
    mov     rdi, [rel fn_qsa_topk]
    mov     esi, 1
    mov     edx, 1
%ifdef MODEL_Q2_GGUF
    mov     ecx, 1024
%else
    mov     ecx, 256
%endif
    mov     r8d, 1
    mov     r9d, 4
    call    dispatch_kernel

.skip_qsa_idx:
    ; k_norm on K before RoPE
    mov     rdi, [rel g_d_k]
    mov     rsi, [r12 + LD_ATTN_A6]
    mov     rdx, [rel g_d_k]
    mov     ecx, [rel g_cfg_nkvh]
    mov     r8d, [rel g_cfg_head_dim]
    mov     r9d, 1
    call    run_rmsnorm

    ; rope_qnorm_kv_write_q4
    mov     rax, [rel g_d_qg]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r12 + LD_ATTN_A5]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_k]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_v]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rsp + 16]     ; full_idx
    imul    rax, [rel g_kvq_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_kq_caches]
    add     rcx, [rel g_d_vq_caches]
    mov     [rel g_kargs + 32], rax
    mov     [rel g_kargs + 48], rcx
    mov     rax, [rsp + 16]     ; full_idx
    imul    rax, [rel g_kvs_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_ks_caches]
    add     rcx, [rel g_d_vs_caches]
    mov     [rel g_kargs + 40], rax
    mov     [rel g_kargs + 56], rcx
    mov     rax, [rel g_d_q]
    mov     [rel g_kargs + 64], rax
    mov     rax, [rel g_d_gate]
    mov     [rel g_kargs + 72], rax
    mov     rax, [rel g_d_pos]
    mov     [rel g_kargs + 80], rax
    mov     eax, [rel g_cfg_nheads]
    mov     [rel g_kargs + 88], eax
    mov     eax, [rel g_cfg_nkvh]
    mov     [rel g_kargs + 96], eax
    mov     eax, [rel g_cfg_head_dim]
    mov     [rel g_kargs + 104], eax
    mov     eax, [rel g_cfg_rope_dim]
    mov     [rel g_kargs + 112], eax
    mov     eax, [rel g_cfg_rope_theta]
    mov     [rel g_kargs + 120], eax
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 128], eax
    mov     rax, [rel g_d_mrope]
    mov     [rel g_kargs + 136], rax
    mov     rdi, [rel fn_rope_kv_q4]
    mov     esi, [rel g_cfg_nheads]
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 18
    call    dispatch_kernel

    ; gqa_q4_sparse_splitk -> g_d_gqa_part_o / g_d_gqa_part_ml
    mov     rax, [rel g_d_q]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rsp + 16]     ; full_idx
    imul    rax, [rel g_kvq_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_kq_caches]
    add     rcx, [rel g_d_vq_caches]
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 24], rcx
    mov     rax, [rsp + 16]     ; full_idx
    imul    rax, [rel g_kvs_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_ks_caches]
    add     rcx, [rel g_d_vs_caches]
    mov     [rel g_kargs + 16], rax
    mov     [rel g_kargs + 32], rcx
    xor     eax, eax
    cmp     dword [rel g_cfg_idx_hd], 0
    je      .gqa_no_topk
    cmp     qword [r12 + LD_ATTN_A7], 0
    je      .gqa_no_topk
    mov     rax, [rel g_d_idx_topk_groups]
.gqa_no_topk:
    mov     [rel g_kargs + 40], rax
    mov     rax, [rel g_d_gqa_part_o]
    mov     [rel g_kargs + 48], rax
    mov     rax, [rel g_d_gqa_part_ml]
    mov     [rel g_kargs + 56], rax
    mov     rax, [rel g_d_pos]
    mov     [rel g_kargs + 64], rax
    mov     eax, [rel g_cfg_nheads]
    mov     [rel g_kargs + 72], eax
    mov     eax, [rel g_cfg_nkvh]
    mov     [rel g_kargs + 80], eax
    mov     eax, [rel g_cfg_head_dim]
    mov     [rel g_kargs + 88], eax
    mov     eax, [rel g_cfg_idx_gbudget]
    mov     [rel g_kargs + 96], eax
    mov     dword [rel g_kargs + 104], SPLIT_K
    mov     rdi, [rel fn_gqa_splitk]
    ; gridX = nkvh * ((nh / nkvh + 7) >> 3)
    mov     eax, [rel g_cfg_nheads]
    xor     edx, edx
    div     dword [rel g_cfg_nkvh]
    add     eax, 7
    shr     eax, 3
    imul    eax, [rel g_cfg_nkvh]
    mov     esi, eax
    mov     edx, SPLIT_K
    mov     ecx, 32
    mov     r8d, 8
    mov     r9d, 14
    call    dispatch_kernel

    ; gqa_q4_splitk_reduce -> g_d_attn_out
    mov     rax, [rel g_d_gqa_part_o]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_gqa_part_ml]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_gate]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_attn_out]
    mov     [rel g_kargs + 24], rax
    mov     esi, [rel g_cfg_nheads]
    mov     [rel g_kargs + 32], esi
    mov     eax, [rel g_cfg_head_dim]
    mov     [rel g_kargs + 40], eax
    mov     dword [rel g_kargs + 48], SPLIT_K
    mov     rdi, [rel fn_gqa_reduce]
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 7
    call    dispatch_kernel

    ; o_proj -> g_d_y
    mov     rdi, [r12 + LD_ATTN_A3]
    mov     rsi, [r12 + LD_ATTN_A4]
    mov     rdx, [rel g_d_attn_out]
    mov     rcx, [rel g_d_y]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, r14d
    call    run_gemv_q4
    inc     qword [rsp + 16]    ; full_idx++

.attn_inject:
    TRACE_LAYER serial, 'Y', g_d_y, [rel g_cfg_hidden]
    call    run_hc_inject
    TRACE_LAYER serial, 'A', g_d_h, [rel g_cfg_hc_d]
    DT_GPU_END
    DT_GPU_BEGIN DT_GPU_ROUTING

    ; --- 3d. MLP Hyper-Connection ---
    mov     rdi, [r12 + LD_MHC_NORM]
    mov     rsi, [r12 + LD_MHC_DOWN_WQ]
    mov     rdx, [r12 + LD_MHC_DOWN_WS]
    mov     rcx, [r12 + LD_MHC_UP_WQ]
    mov     r8,  [r12 + LD_MHC_UP_WS]
    mov     r9,  [r12 + LD_MHC_INJECT]
    call    run_hc_mix
    TRACE_LAYER serial, 'M', g_d_x, [rel g_cfg_hidden]

    ; --- 3e. Sparse MoE (Router + Top-K + Batched dp4a Experts) ---
    mov     rdi, [r12 + LD_MOE_ROUTER]
    mov     rsi, [rel g_d_x]
    mov     rdx, [rel g_d_router]
    mov     ecx, [rel g_cfg_nexp]
    mov     r8d, [rel g_cfg_hidden]
    call    run_gemv_f32
%ifdef GPU_MATH
    ; The shared gate reads the same input, so both projections can share a launch.
    cmp     byte [rel gpu_math_early_gate], 0
    je      .gate_later
    mov     rdi, [r12 + LD_SH_GATE_W]
    mov     rsi, [rel g_d_x]
    mov     rdx, [rel g_d_sh_glogit]
    mov     ecx, 1
    mov     r8d, [rel g_cfg_hidden]
    call    run_gemv_f32
.gate_later:
%endif

    mov     rax, [rel g_d_router]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_exp_ids]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_exp_w]
    mov     [rel g_kargs + 16], rax
    mov     eax, [rel g_cfg_nexp]
    mov     [rel g_kargs + 24], eax
    mov     eax, [rel g_cfg_topk]
    mov     [rel g_kargs + 32], eax
    mov     rdi, [rel fn_moe_router]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, MODEL_ROUTER_BLOCK
    mov     r8d, 1
    mov     r9d, 5
    call    dispatch_kernel
    TRACE_LAYER serial, 'R', g_d_exp_ids, [rel g_cfg_topk]

    ; Quantize g_d_x once -> g_d_xq/g_d_xmeta
    mov     rdi, [rel g_d_x]
    mov     rsi, [rel g_d_xq]
    mov     rdx, [rel g_d_xmeta]
    mov     ecx, [rel g_cfg_hidden]
    shr     ecx, 5
    call    run_quant_q8

    ; Resolve host-cached expert slots (or return g_d_exp_ids when resident)
%ifdef EXPERIMENTAL_DECODE_PAIR
    cmp     byte [rel g_dual_gpu], 0
    je      .serial_experts
    cmp     qword [rel peer_bytes], 0
    je      .serial_experts
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .serial_experts
    mov     rdi, r12
    mov     esi, ebp
    call    decode_pair_moe
    jmp     .experts_done
.serial_experts:
%endif
    GM_ACTIVE gpu_math_flush
    DT_GPU_END
    DT_ENTER DT_GPU_WAIT
    mov     rdi, r12
    mov     esi, ebp
    call    expert_cache_prepare_decode
    DT_ENTER DT_LAUNCH
    DT_GPU_BEGIN DT_GPU_EXPERTS
    mov     r13, rax
    mov     edi, [rel g_cfg_topk]
    call    run_routed_experts
    DT_GPU_END
    DT_GPU_BEGIN DT_GPU_SHARED
%ifdef EXPERIMENTAL_DECODE_PAIR
.experts_done:
%endif
    ; --- 3f. Shared Expert + Sigmoid Gate (reuses g_d_x quantized for moe_gate_up) ---
    mov     rdi, [r12 + LD_SH_GATE_UP_WQ]
    mov     rsi, [r12 + LD_SH_GATE_UP_WS]
    mov     rcx, [rel g_d_sh_gu]
    mov     r8d, [rel g_cfg_sh_inter]
    shl     r8d, 1
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4_preq

    mov     rax, [rel g_d_sh_gu]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_sh_act]
    mov     [rel g_kargs + 8], rax
    mov     eax, [rel g_cfg_sh_inter]
    mov     [rel g_kargs + 16], eax
    mov     rdi, [rel fn_swiglu]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 3
    call    dispatch_kernel

%ifdef EXPERIMENTAL_DECODE_PAIR
    ; The shared gate and SiLU only read the input. The down projection
    ; reuses its Q8 storage, so join the helper before that first write.
    call    decode_pair_merge
%endif
    mov     rdi, [r12 + LD_SH_DOWN_WQ]
    mov     rsi, [r12 + LD_SH_DOWN_WS]
    mov     rdx, [rel g_d_sh_act]
    mov     rcx, [rel g_d_sh_out]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, [rel g_cfg_sh_inter]
    call    run_gemv_q4

%ifdef GPU_MATH
    cmp     byte [rel gpu_math_early_gate], 0
    jne     .gate_ready
%endif
    mov     rdi, [r12 + LD_SH_GATE_W]
    mov     rsi, [rel g_d_x]
    mov     rdx, [rel g_d_sh_glogit]
    mov     ecx, 1
    mov     r8d, [rel g_cfg_hidden]
    call    run_gemv_f32
.gate_ready:

    mov     rax, [rel g_d_y]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_sh_out]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_sh_glogit]
    mov     [rel g_kargs + 16], rax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 24], eax
    mov     rdi, [rel fn_add_gated]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 4
    call    dispatch_kernel

    call    run_hc_inject
    TRACE_LAYER serial, 'E', g_d_h, [rel g_cfg_hc_d]
    DT_GPU_END

%ifdef EXPERT_LOOKAHEAD
    cmp     qword [rsp + 24], 0
    je      .layer_complete
    inc     dword [rsp + 4]
    mov     eax, [rsp + 4]
    cmp     eax, [rel g_pf_B]
    jae     .layer_complete
    ; All rows of this layer advance the same recurrent or KV slice.
    cmp     dword [r12 + LD_LAYER_TYPE], LAYER_FULL_ATTN
    je      .same_full
    dec     qword [rsp + 8]
    jmp     .row
.same_full:
    dec     qword [rsp + 16]
    jmp     .row
.layer_complete:
%endif
    mov     eax, ebp
    inc     eax
    cmp     eax, [rel g_cfg_nlayers]
    jae     .no_next_ram
    extern expert_ram_prefetch_ahead
    DT_ENTER DT_READAHEAD
    mov     edi, ebp
    call    expert_ram_prefetch_ahead
    DT_ENTER DT_LAUNCH
.no_next_ram:

    inc     ebp
    jmp     .layer_lp

.final_head:
%ifdef MODEL_Q2_GGUF
    cmp     byte [rel q2_capturing], 0
    je      .normal_head
    COPY_RESIDUAL peer_decode, g_d_h
    mov     rdi, [rel g_stream]
    call    cuda_graph_end_instantiate
    mov     [rel q2_graph_peer], rax
    RESTORE_PRIMARY
    mov     rdi, [rel g_stream]
    call    cuda_graph_begin
    jmp     .head_ready
.normal_head:
%endif
    RESTORE_PRIMARY
.head_ready:
    cmp     dword [rsp + 0], 0
    je      .rec_done

    DT_ENTER DT_SELECT
    call    engine_launch_head
.rec_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint32 engine_forward_token(uint32 token_id, uint32 pos, uint32 compute_logits)
; Alias: qwen4_forward_token
; Uploads embedding + PLE + pos, then executes all layers via cuGraphLaunch.
; ----------------------------------------------------------------------------
engine_forward_token:
qwen4_forward_token:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16             ; 5*8 + 8 + 16 = 64 (16B aligned)
    mov     [rsp + 0], edi      ; token_id
    mov     [rsp + 4], esi      ; pos
    mov     [rsp + 8], edx      ; compute_logits
    mov     edi, [rsp + 0]
    mov     esi, [rsp + 4]
    call    cuda_note_step

    ; 1. Host embed_tokens[token_id] (FP16 -> FP32, replicated hc_count times)
    mov     edx, [rsp + 4]
    lea     rsi, [rel g_host_h]
    call    stage_embedding

    mov     rdi, [rel g_d_h]
    lea     rsi, [rel g_host_h]
    mov     edx, [rel g_cfg_hc_d]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

    ; 2. Host PLE n-gram lookup (async upload if .ple.bin loaded)
    mov     edi, [rsp + 0]
    call    host_lookup_ple

    ; 3. Async upload 4-byte pos -> g_d_pos
    mov     eax, [rsp + 4]
    mov     [rel g_pos_host], eax
    mov     rdi, [rel g_d_pos]
    lea     rsi, [rel g_pos_host]
    mov     edx, 4
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
    DT_ENTER DT_LAUNCH

    ; 4. Execute all layers (CUDA Graph when resident, direct launch when host-cached)
%ifdef MODEL_Q2_GGUF
    cmp     dword [rel g_expert_cache_mode], EXPERT_Q2_RESIDENT
    jne     .standard_pass
    mov     rdi, [rel g_graph_decode]
    mov     rsi, [rel g_stream]
    call    cuda_graph_launch
    lea     rdi, [rel peer_rt]
    call    switch_device
    mov     rdi, [rel q2_graph_peer]
    mov     rsi, [rel g_stream]
    call    cuda_graph_launch
    RESTORE_PRIMARY
    cmp     dword [rsp + 8], 0
    je      .post_pass
    mov     rdi, [rel q2_graph_head]
    jmp     .do_launch
.standard_pass:
%endif
    cmp     dword [rel g_expert_cache_mode], EXPERT_RESIDENT_SLAB
    jne     .direct_pass
    mov     rdi, [rel g_graph_prefill]
    cmp     dword [rsp + 8], 0
    je      .do_launch
    mov     rdi, [rel g_graph_decode]
.do_launch:
    mov     rsi, [rel g_stream]
    call    cuda_graph_launch
    jmp     .post_pass
.direct_pass:
    GM_ALWAYS gpu_math_begin_pass
    mov     edi, [rsp + 8]
    call    record_forward_pass
    GM_ACTIVE gpu_math_flush
.post_pass:

    ; 5. Download 4-byte next_token (only if compute_logits != 0) & sync stream
    cmp     dword [rsp + 8], 0
    je      .sync_only

    lea     rdi, [rel g_out_tok_host]
    mov     rsi, [rel g_d_out_tok]
    mov     edx, 4
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async

    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    GM_ACTIVE gpu_math_end_pass
    mov     eax, [rel g_out_tok_host]
    jmp     .fwd_ret

.sync_only:
    DT_ENTER DT_GPU_WAIT
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    GM_ACTIVE gpu_math_end_pass
    xor     eax, eax

.fwd_ret:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
