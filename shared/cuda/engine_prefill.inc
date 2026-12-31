; ============================================================================
; engine_prefill.inc — Batched Tensor Core Prefill Sub-Pipelines & Chunk Driver
; Included inside shared/cuda/engine.asm (.text section).
; ============================================================================

; ----------------------------------------------------------------------------
; Helper: pf_run_ple_layer(void)
; Executes batched Per-Layer Embedding projection + dilated conv1d (g_pf_B).
; ----------------------------------------------------------------------------
pf_run_ple_layer:
    push    r13
    mov     rax, [rel g_model_base]
    add     rax, [rax + Q4H_OFF_GPU_SLAB]
    add     rax, [rel g_off_ple_gpu]
    mov     r13, rax

    mov     rdi, [r13 + PLE_GPU_KEY_WQ]
    mov     rsi, [r13 + PLE_GPU_KEY_WS]
    mov     rdx, [rel g_d_pf_ple_emb]
    mov     rcx, [rel g_d_pf_ple_k]
    mov     r8d, [rel g_cfg_hc_d]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemm_q4_tc

    mov     rdi, [r13 + PLE_GPU_VAL_WQ]
    mov     rsi, [r13 + PLE_GPU_VAL_WS]
    mov     rcx, [rel g_d_pf_ple_v]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemm_q4_tc_preq

    mov     rdi, [rel g_d_pf_ple_k]
    mov     rsi, [r13 + PLE_GPU_NORM_KEY]
    mov     rdx, [rel g_d_pf_ple_kn]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm_b

    mov     rdi, [rel g_d_pf_h]
    mov     rsi, [r13 + PLE_GPU_NORM_Q]
    mov     rdx, [rel g_d_pf_ple_qn]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm_b

    mov     rax, [rel g_d_pf_ple_kn]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_ple_qn]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_ple_v]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_ple_gated]
    mov     [rel g_kargs + 24], rax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 32], edx
    mov     esi, [rel g_cfg_hc]
    mov     [rel g_kargs + 40], esi
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 48], eax
    mov     rdi, [rel fn_ple_gate_b]
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 7
    call    dispatch_kernel

    mov     rdi, [rel g_d_pf_ple_gated]
    mov     rsi, [r13 + PLE_GPU_NORM_CONV]
    mov     rdx, [rel g_d_pf_ple_gnorm]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm_b

    mov     rax, [rel g_d_pf_ple_gnorm]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_ple_cstate]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r13 + PLE_GPU_CONV1D]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_ple_cout]
    mov     [rel g_kargs + 24], rax
    mov     eax, [rel g_pf_B]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_cfg_hc_d]
    mov     [rel g_kargs + 40], eax
    mov     ecx, [rel g_cfg_ple_convk]
    mov     [rel g_kargs + 48], ecx
    mov     ecx, [rel g_cfg_ple_dil]
    mov     [rel g_kargs + 56], ecx
    mov     rdi, [rel fn_conv1d_b]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 8
    call    dispatch_kernel

    mov     edx, [rel g_pf_B]
    imul    edx, [rel g_cfg_hc_d]
    mov     rdi, [rel g_d_pf_h]
    mov     rsi, [rel g_d_pf_ple_gated]
    call    run_vec_add

    mov     edx, [rel g_pf_B]
    imul    edx, [rel g_cfg_hc_d]
    mov     rdi, [rel g_d_pf_h]
    mov     rsi, [rel g_d_pf_ple_cout]
    call    run_vec_add
    pop     r13
    ret

; ----------------------------------------------------------------------------
; Helper: pf_run_deltanet_chunks(rdi=layer_desc, rsi=lin_idx, edx=qkv_dim, ecx=v_dim)
; Runs deltanet_prefill_chunk in SMEM-safe sub-chunks of <= 256 tokens, or
; fast WY-Chunked Tensor Core DeltaNet when hd == 128 && B >= 32.
; ----------------------------------------------------------------------------
pf_run_deltanet_chunks:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx
    mov     r15d, ecx

    cmp     byte [rel g_verify_serial_dense], 0
    jne     .dn_decode_rows
    cmp     byte [rel pf_reference], 0
    jne     .dn_serial
    ; Aliases W,U,Qd,Kd into dead g_d_pf_qkv and M,gexp into dead g_d_pf_hnorm
    cmp     dword [rel g_cfg_linhd], 128
    jne     .dn_serial
    mov     eax, [rel g_pf_B]
    cmp     eax, 32
    jl      .dn_serial

    mov     ecx, [rel g_cfg_linvh]
    imul    rcx, rax
    imul    rcx, 128
    shl     rcx, 1              ; stride = nvh * B * 128 * 2 bytes (per FP16 buffer)
    lea     rdx, [rcx * 4]      ; 4 buffers (W, U, Qd, Kd)
    ; QKV is also the MoE scatter buffer. Its allocation can be larger
    ; than qkv_dim * capacity, notably for Flash Next's 48 value heads.
    mov     rax, [rel g_d_pf_qkv_conv]
    sub     rax, [rel g_d_pf_qkv]
    cmp     rdx, rax
    ja      .dn_serial

    mov     eax, [rel g_pf_B]
    add     eax, 31
    shr     eax, 5              ; nchunks = (B + 31) / 32
    mov     [rsp + 0], eax      ; nchunks
    mov     [rsp + 8], rcx      ; buf_stride

    mov     rdx, [rel g_d_pf_qkv_conv]
    mov     [rel g_kargs + 0], rdx
    mov     rdx, [rel g_d_pf_a]
    mov     [rel g_kargs + 8], rdx
    mov     rdx, [rel g_d_pf_b]
    mov     [rel g_kargs + 16], rdx
    mov     rdx, [rel g_d_slab]
    mov     rsi, rdx
    add     rdx, [r12 + LD_ATTN_A6]
    add     rsi, [r12 + LD_ATTN_A7]
    mov     [rel g_kargs + 24], rdx
    mov     [rel g_kargs + 32], rsi

    mov     rdx, [rel g_d_pf_qkv] ; W
    mov     [rel g_kargs + 40], rdx
    add     rdx, rcx            ; U
    mov     [rel g_kargs + 48], rdx
    add     rdx, rcx            ; Qd
    mov     [rel g_kargs + 56], rdx
    add     rdx, rcx            ; Kd
    mov     [rel g_kargs + 64], rdx

    mov     rdx, [rel g_d_pf_hnorm] ; M
    mov     [rel g_kargs + 72], rdx
    mov     eax, [rel g_cfg_linvh]
    imul    rax, [rsp + 0]
    shl     rax, 11             ; nvh * nchunks * 32 * 32 * 2 bytes
    add     rdx, rax            ; gexp
    mov     [rel g_kargs + 80], rdx

    mov     eax, [rel g_pf_B]
    mov     [rel g_kargs + 88], eax
    mov     eax, [rel g_cfg_linkh]
    mov     [rel g_kargs + 96], eax
    mov     esi, [rel g_cfg_linvh]
    mov     [rel g_kargs + 104], esi
    mov     dword [rel g_kargs + 112], 128

    mov     rdi, [rel fn_dn_wy_prep]
    mov     edx, [rsp + 0]      ; gridY = nchunks
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 15
    call    dispatch_kernel

    ; Launch deltanet_wy_recur_tc(W, U, Qd, Kd, M, gexp, state, out, B, nvh, hd)
    mov     rcx, [rsp + 8]
    mov     rdx, [rel g_d_pf_qkv]
    mov     [rel g_kargs + 0], rdx
    add     rdx, rcx
    mov     [rel g_kargs + 8], rdx
    add     rdx, rcx
    mov     [rel g_kargs + 16], rdx
    add     rdx, rcx
    mov     [rel g_kargs + 24], rdx

    mov     rdx, [rel g_d_pf_hnorm]
    mov     [rel g_kargs + 32], rdx
    mov     eax, [rel g_cfg_linvh]
    imul    rax, [rsp + 0]
    shl     rax, 11
    add     rdx, rax
    mov     [rel g_kargs + 40], rdx

    mov     rax, r13
    imul    rax, [rel g_lin_ssm_stride]
    add     rax, [rel g_d_lin_ssm]
    mov     [rel g_kargs + 48], rax
    mov     rax, [rel g_d_pf_attn_out]
    mov     [rel g_kargs + 56], rax
    mov     eax, [rel g_pf_B]
    mov     [rel g_kargs + 64], eax
    mov     esi, [rel g_cfg_linvh]
    mov     [rel g_kargs + 72], esi
    mov     dword [rel g_kargs + 80], 128

    mov     rdi, [rel fn_dn_wy_recur]
    mov     edx, 4              ; gridY = hd / 32 = 4
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 11
    call    dispatch_kernel
    jmp     .done

.dn_serial:
    xor     ebx, ebx            ; token offset = 0

.lp:
    mov     eax, [rel g_pf_B]
    sub     eax, ebx
    jle     .done
    cmp     eax, 256
    jle     .ok_sub
    mov     eax, 256
.ok_sub:
    mov     [rsp + 0], eax      ; sub_b

    mov     rax, rbx
    imul    rax, r14
    shl     rax, 2
    add     rax, [rel g_d_pf_qkv_conv]
    mov     [rel g_kargs + 0], rax

    mov     eax, [rel g_cfg_linvh]
    imul    rax, rbx
    shl     rax, 2
    mov     rcx, rax
    add     rax, [rel g_d_pf_a]
    add     rcx, [rel g_d_pf_b]
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 16], rcx

    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [r12 + LD_ATTN_A6]
    add     rcx, [r12 + LD_ATTN_A7]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], rcx

    mov     rax, r13
    imul    rax, [rel g_lin_ssm_stride]
    add     rax, [rel g_d_lin_ssm]
    mov     [rel g_kargs + 40], rax

    mov     rax, rbx
    imul    rax, r15
    shl     rax, 2
    add     rax, [rel g_d_pf_attn_out]
    mov     [rel g_kargs + 48], rax

    mov     eax, [rsp + 0]
    mov     [rel g_kargs + 56], eax
    mov     eax, [rel g_cfg_linkh]
    mov     [rel g_kargs + 64], eax
    mov     esi, [rel g_cfg_linvh]
    mov     [rel g_kargs + 72], esi
    mov     edx, [rel g_cfg_linhd]
    mov     [rel g_kargs + 80], edx
    shr     edx, 5              ; gridY = hd / 32
    mov     rdi, [rel fn_deltanet_pf]
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 11
    call    dispatch_kernel

    add     ebx, [rsp + 0]
    jmp     .lp

; Grouped verify must update DeltaNet with the same one-token kernel as decode.
; The chunk kernel is close, but a 1e-7 residual is enough to swap later experts.
.dn_decode_rows:
    xor     ebx, ebx
.dn_decode_row:
    cmp     ebx, [rel g_pf_B]
    jae     .done
    mov     eax, ebx
    imul    eax, r14d
    shl     rax, 2
    add     rax, [rel g_d_pf_qkv_conv]
    mov     [rel g_kargs + 0], rax
    mov     eax, ebx
    imul    eax, [rel g_cfg_linvh]
    shl     rax, 2
    mov     rcx, rax
    add     rax, [rel g_d_pf_a]
    add     rcx, [rel g_d_pf_b]
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 16], rcx
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [r12 + LD_ATTN_A6]
    add     rcx, [r12 + LD_ATTN_A7]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], rcx
    mov     rax, r13
    imul    rax, [rel g_lin_ssm_stride]
    add     rax, [rel g_d_lin_ssm]
    mov     [rel g_kargs + 40], rax
    mov     eax, ebx
    imul    eax, r15d
    shl     rax, 2
    add     rax, [rel g_d_pf_attn_out]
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
    inc     ebx
    jmp     .dn_decode_row

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Helper: pf_run_qsa_indexer(rdi=layer_desc, rsi=full_idx)
; Runs batched QSA indexer prep + group scoring & top-k.
; Expects g_d_pf_x already quantized in g_d_pf_xq/g_d_pf_xmeta.
; ----------------------------------------------------------------------------
pf_run_qsa_indexer:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rdi
    mov     r15, rsi

    mov     rax, [rel g_model_base]
    add     rax, [rax + Q4H_OFF_GPU_SLAB]
    add     rax, [r12 + LD_ATTN_A7]
    mov     r13, rax            ; host ptr to QSA_IDX_DESC

    mov     rdi, [r13 + QSA_IDX_QK_WQ]
    mov     rsi, [r13 + QSA_IDX_QK_WS]
    mov     rcx, [rel g_d_pf_idx_qk]
    mov     r8d, [rel g_cfg_idx_nh]
    add     r8d, [rel g_cfg_idx_kvh]
    imul    r8d, [rel g_cfg_idx_hd]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemm_q4_tc_preq

    mov     rax, r15
    imul    rax, [rel g_idx_k_layer_stride]
    add     rax, [rel g_d_idx_k_caches]
    mov     r14, rax            ; kcache_L

    ; Fast Tensor Core Q16-block path when idx_nh == 4 && idx_hd == 128 && GQA supports FlashTC
    cmp     byte [rel pf_reference], 0
    jne     .qsa_fallback
    cmp     dword [rel g_cfg_idx_nh], 4
    jne     .qsa_fallback
    cmp     dword [rel g_cfg_idx_hd], 128
    jne     .qsa_fallback
    mov     eax, [rel g_cfg_nheads]
    test    eax, 3
    jnz     .qsa_fallback
    xor     edx, edx
    div     dword [rel g_cfg_nkvh]
    test    eax, 3
    jnz     .qsa_fallback
    cmp     dword [rel g_cfg_head_dim], 256
    ja      .qsa_fallback

    ; Always update compressed K cache + 4-token tail
    mov     rax, [rel g_d_pf_idx_qk]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r13 + QSA_IDX_K_LN]
    mov     [rel g_kargs + 8], rax
    mov     rax, r15
    imul    rax, [rel g_idx_tail_stride]
    add     rax, [rel g_d_idx_tails]
    mov     [rel g_kargs + 16], rax
    mov     [rel g_kargs + 24], r14
    mov     eax, [rel g_pf_start_pos]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_pf_B]
    mov     [rel g_kargs + 40], eax
    mov     eax, [rel g_cfg_idx_nh]
    mov     [rel g_kargs + 48], eax
    mov     eax, [rel g_cfg_idx_hd]
    mov     [rel g_kargs + 56], eax
    mov     eax, [rel g_cfg_rope_dim]
    mov     [rel g_kargs + 64], eax
    mov     eax, [rel g_cfg_rope_theta]
    mov     [rel g_kargs + 72], eax
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 80], eax
    mov     rax, [rel g_d_mrope]
    mov     [rel g_kargs + 88], rax
    mov     rdi, [rel fn_qsa_prep_k]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 1
    mov     r9d, 12
    call    dispatch_kernel

    ; max_ngrp_blk = (start_pos + ((B - 1) & ~15)) >> 2
    mov     eax, [rel g_pf_B]
    sub     eax, 1
    and     eax, ~15
    add     eax, [rel g_pf_start_pos]
    shr     eax, 2
    cmp     eax, [rel g_cfg_idx_gbudget]
    jle     .done
    mov     [rsp + 4], eax      ; max_ngrp_blk

    ; Parallel QSA Q norm + RoPE -> FP16 [B, idx_nh, idx_hd]
    mov     rax, [rel g_d_pf_idx_qk]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r13 + QSA_IDX_Q_LN]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_idx_q]
    mov     [rel g_kargs + 16], rax
    mov     eax, [rel g_pf_start_pos]
    mov     [rel g_kargs + 24], eax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 32], edx
    mov     esi, [rel g_cfg_idx_nh]
    mov     [rel g_kargs + 40], esi
    mov     eax, [rel g_cfg_idx_hd]
    mov     [rel g_kargs + 48], eax
    mov     eax, [rel g_cfg_rope_dim]
    mov     [rel g_kargs + 56], eax
    mov     eax, [rel g_cfg_rope_theta]
    mov     [rel g_kargs + 64], eax
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 72], eax
    mov     rax, [rel g_d_mrope]
    mov     [rel g_kargs + 80], rax
    mov     rdi, [rel fn_qsa_prep_q16]
    mov     ecx, 128
    mov     r8d, 1
    mov     r9d, 11
    call    dispatch_kernel

    ; num_qblks = (B + 15) >> 4
    mov     eax, [rel g_pf_B]
    add     eax, 15
    shr     eax, 4
    mov     [rsp + 0], eax      ; num_qblks

    ; 1-launch Q16 block QSA scoring
    mov     rax, [rel g_d_pf_idx_q]
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], r14
    mov     rax, [rel g_d_pf_idx_scores]
    mov     [rel g_kargs + 16], rax
    mov     eax, [rel g_pf_start_pos]
    mov     [rel g_kargs + 24], eax
    mov     eax, [rel g_pf_B]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_cfg_idx_nh]
    mov     [rel g_kargs + 40], eax
    mov     eax, [rel g_cfg_idx_hd]
    mov     [rel g_kargs + 48], eax
    mov     eax, [rel g_cfg_idx_gbudget]
    mov     [rel g_kargs + 56], eax
    mov     eax, [rel g_idx_max_groups]
    mov     [rel g_kargs + 64], eax
    mov     rdi, [rel fn_qsa_score_blk]
    mov     esi, [rsp + 4]
    add     esi, 31
    shr     esi, 5              ; gridX = (max_ngrp_blk + 31) / 32
    mov     edx, [rsp + 0]      ; gridY = num_qblks
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 9
    call    dispatch_kernel

    ; 1-launch Q16 block top-k
    mov     rax, [rel g_d_pf_idx_scores]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_idx_topk]
    mov     [rel g_kargs + 8], rax
    mov     eax, [rel g_pf_start_pos]
    mov     [rel g_kargs + 16], eax
    mov     esi, [rsp + 0]
    mov     [rel g_kargs + 24], esi
    mov     eax, [rel g_cfg_idx_gbudget]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_idx_max_groups]
    mov     [rel g_kargs + 40], eax
    mov     rdi, [rel fn_qsa_topk_blk]
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 6
    call    dispatch_kernel
    jmp     .done

.qsa_fallback:
    mov     rax, [rel g_d_pf_idx_qk]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [r13 + QSA_IDX_Q_LN]
    add     rcx, [r13 + QSA_IDX_K_LN]
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 16], rcx
    mov     rax, [rel g_d_pf_idx_q]
    mov     [rel g_kargs + 24], rax
    mov     rax, r15
    imul    rax, [rel g_idx_tail_stride]
    add     rax, [rel g_d_idx_tails]
    mov     [rel g_kargs + 32], rax
    mov     [rel g_kargs + 40], r14
    mov     eax, [rel g_pf_start_pos]
    mov     [rel g_kargs + 48], eax
    mov     eax, [rel g_pf_B]
    mov     [rel g_kargs + 56], eax
    mov     eax, [rel g_cfg_idx_nh]
    mov     [rel g_kargs + 64], eax
    mov     eax, [rel g_cfg_idx_hd]
    mov     [rel g_kargs + 72], eax
    mov     eax, [rel g_cfg_rope_dim]
    mov     [rel g_kargs + 80], eax
    mov     eax, [rel g_cfg_rope_theta]
    mov     [rel g_kargs + 88], eax
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 96], eax
    mov     rax, [rel g_d_mrope]
    mov     [rel g_kargs + 104], rax
    mov     rdi, [rel fn_qsa_prep_b]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 1
    mov     r9d, 14
    call    dispatch_kernel

    xor     ebx, ebx            ; s_off = 0
.sub_lp:
    mov     eax, [rel g_pf_B]
    sub     eax, ebx
    jle     .done
    cmp     eax, 16
    jle     .ok_sub
    mov     eax, 16
.ok_sub:
    mov     [rsp + 0], eax      ; sub_B

    ; idx_q_sub = g_d_pf_idx_q + s_off * idx_nh * idx_hd * 4
    mov     eax, [rel g_cfg_idx_nh]
    imul    eax, [rel g_cfg_idx_hd]
    imul    rax, rbx
    shl     rax, 2
    add     rax, [rel g_d_pf_idx_q]
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], r14
    mov     rax, [rel g_d_pf_idx_scores]
    mov     [rel g_kargs + 16], rax
    mov     eax, [rel g_pf_start_pos]
    add     eax, ebx
    mov     [rsp + 4], eax      ; sub_start
    mov     [rel g_kargs + 24], eax
    mov     eax, [rsp + 0]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_cfg_idx_nh]
    mov     [rel g_kargs + 40], eax
    mov     eax, [rel g_cfg_idx_hd]
    mov     [rel g_kargs + 48], eax
    mov     eax, [rel g_cfg_idx_gbudget]
    mov     [rel g_kargs + 56], eax
    mov     eax, [rel g_idx_max_groups]
    mov     [rel g_kargs + 64], eax
    mov     rdi, [rel fn_qsa_score_b]
    mov     esi, 256
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 9
    call    dispatch_kernel

    ; qsa_topk_groups_subbatch
    mov     rax, [rel g_d_pf_idx_scores]
    mov     [rel g_kargs + 0], rax
    mov     eax, [rel g_cfg_idx_gbudget]
    imul    rax, rbx
    shl     rax, 2
    add     rax, [rel g_d_pf_idx_topk]
    mov     [rel g_kargs + 8], rax
    mov     eax, [rsp + 4]
    mov     [rel g_kargs + 16], eax
    mov     esi, [rsp + 0]
    mov     [rel g_kargs + 24], esi
    mov     eax, [rel g_cfg_idx_gbudget]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_idx_max_groups]
    mov     [rel g_kargs + 40], eax
    mov     rdi, [rel fn_qsa_topk_b]
    ; esi already holds sub_B
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 6
    call    dispatch_kernel

    add     ebx, [rsp + 0]
    jmp     .sub_lp

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Helper: pf_run_moe_and_shared(rdi=layer_desc)
; Executes batched router -> bucketed Tensor Core MoE -> shared expert -> inject.
; ----------------------------------------------------------------------------
; Sum of ceil(count / 32) is bounded by total / 32 + nexp.
%macro PF_EXPERT_GRID 0
    mov     ecx, [rel g_pf_B]
    imul    ecx, [rel g_cfg_topk]
    shr     ecx, 5
    add     edx, ecx
%endmacro

pf_run_moe_and_shared:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8              ; 4*8 + 8 + 8 = 48 (16B aligned)
    mov     r12, rdi
    mov     r13d, esi

    cmp     byte [rel g_verify_serial_dense], 0
    jne     .serial_verify_moe
    mov     rdi, [r12 + LD_MOE_ROUTER]
    mov     rsi, [rel g_d_pf_x]
    mov     rdx, [rel g_d_pf_router]
    mov     ecx, [rel g_cfg_nexp]
    mov     r8d, [rel g_cfg_hidden]
    cmp     ecx, 256
    jne     .generic_scores
    cmp     r8d, 2048
    jne     .generic_scores
    cmp     byte [rel g_verify_serial_dense], 0
    jne     .generic_scores
    test    dword [rel g_pf_B], 15
    jnz     .generic_scores
    add     rdi, [rel g_d_slab]
    mov     [rel g_kargs], rdi
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     rdi, [rel fn_router_quad]
    mov     esi, 16
    mov     edx, [rel g_pf_B]
    shr     edx, 4
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 3
    call    dispatch_kernel
    jmp     .scores_ready
.generic_scores:
    call    run_gemm_f32_b
.scores_ready:
    ; moe_router_topk_batched(logits, ids, weights, nexp, topk) -- 5 params, grid.x = B
    mov     rax, [rel g_d_pf_router]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_exp_ids]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_exp_w]
    mov     [rel g_kargs + 16], rax
    mov     eax, [rel g_cfg_nexp]
    mov     [rel g_kargs + 24], eax
    mov     eax, [rel g_cfg_topk]
    mov     [rel g_kargs + 32], eax
    mov     rdi, [rel fn_moe_rtr_b]
    mov     esi, [rel g_pf_B]
    mov     edx, 1
    mov     ecx, MODEL_ROUTER_BLOCK
    mov     r8d, 1
    mov     r9d, 5
    call    dispatch_kernel
    TRACE_LAYER prefill, 'R', g_d_pf_exp_ids, [rel g_cfg_topk]

    ; Reuse dead router scores for sorted slot -> original token * topk + rank.
    mov     rax, [rel g_d_pf_exp_ids]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_exp_w]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_moe_tasks]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_moe_tok_idx]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_pf_moe_sorted_w]
    mov     [rel g_kargs + 32], rax
    mov     eax, [rel g_pf_B]
    mov     [rel g_kargs + 40], eax
    mov     eax, [rel g_cfg_topk]
    mov     [rel g_kargs + 48], eax
    mov     eax, [rel g_cfg_nexp]
    mov     [rel g_kargs + 56], eax
    mov     rax, [rel g_d_pf_router]
    mov     [rel g_kargs + 64], rax
    mov     rdi, [rel fn_moe_bucket]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, MODEL_BUCKET_BLOCK
    mov     r8d, 1
    mov     r9d, 9
    call    dispatch_kernel

    mark routing
    ; Quantize g_d_pf_x [B, hidden] once (reused by MoE gate_up and shared expert)
    mov     rdi, [rel g_d_pf_x]
    mov     rsi, [rel g_d_pf_xq]
    mov     rdx, [rel g_d_pf_xmeta]
    mov     ecx, [rel g_pf_B]
    mov     r8d, [rel g_cfg_hidden]
    shr     r8d, 5
    call    run_quant_q8_bm
    jmp     .dense_x_ready
.serial_verify_moe:
    mov     rdi, r12
    mov     esi, r13d
    call    moe_serial_verify_rows
    TRACE_LAYER prefill, 'R', g_d_pf_exp_ids, [rel g_cfg_topk]
    jmp     .moe_done
.dense_x_ready:

    mark expert_conversion
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    je      .pf_moe_cached
%ifdef MODEL_Q2_GGUF
    cmp     dword [rel g_expert_cache_mode], EXPERT_Q2_RESIDENT
    jne     .gu_ready
    mov     edi, r13d
    xor     esi, esi
    call    expand_q2_layer
    mark expert_expand
.gu_ready:
%endif
    ; moe_gate_up_grouped_tc -> g_d_pf_moe_act [B*topk, moe_inter]
    mov     rdi, r12
    call    expert_cache_gate_up_ptrs
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     rax, [rel g_d_pf_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_pf_moe_tasks]
    mov     [rel g_kargs + 32], rax
    mov     rax, [rel g_d_pf_moe_tok_idx]
    mov     [rel g_kargs + 40], rax
    mov     rax, [rel g_d_pf_moe_act]
    mov     [rel g_kargs + 48], rax
    mov     eax, [rel g_cfg_moe_inter]
    mov     [rel g_kargs + 56], eax
    mov     ecx, [rel g_cfg_hidden]
    shr     ecx, 5
    mov     [rel g_kargs + 64], ecx
    mov     edx, [rel g_cfg_nexp]
    mov     ecx, [rel g_pf_B]
    mov     [rel g_kargs + 72], ecx
    mov     rdi, [rel fn_moe_gu_tc]
    lea     esi, [eax + 63]
    shr     esi, 6
    PF_EXPERT_GRID
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 10
    call    dispatch_kernel

    mark expert_gate_up
    ; Quantize sorted g_d_pf_moe_act [B*topk, moe_inter]
    mov     rdi, [rel g_d_pf_moe_act]
    mov     rsi, [rel g_d_pf_moe_xq]
    mov     rdx, [rel g_d_pf_moe_xmeta]
    mov     ecx, [rel g_pf_B]
    imul    ecx, [rel g_cfg_topk]
    mov     r8d, [rel g_cfg_moe_inter]
    shr     r8d, 5
    call    run_quant_q8_bm

    mark expert_conversion
    ; moe_down_grouped_tc -> g_d_pf_qkv [B, topk, hidden]
    mov     rdi, r12
    call    expert_cache_down_ptrs
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     rax, [rel g_d_pf_moe_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_moe_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_pf_moe_tasks]
    mov     [rel g_kargs + 32], rax
    mov     rax, [rel g_d_pf_router]
    mov     [rel g_kargs + 40], rax
    mov     rax, [rel g_d_pf_moe_sorted_w]
    mov     [rel g_kargs + 48], rax
    mov     rax, [rel g_d_pf_qkv]
    mov     [rel g_kargs + 56], rax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 64], eax
    mov     ecx, [rel g_cfg_moe_inter]
    shr     ecx, 5
    mov     [rel g_kargs + 72], ecx
    mov     edx, [rel g_cfg_nexp]
    mov     ecx, [rel g_pf_B]
    imul    ecx, [rel g_cfg_topk]
    mov     [rel g_kargs + 80], ecx
    mov     rdi, [rel fn_moe_dn_tc]
    lea     esi, [eax + 63]
    shr     esi, 6
    PF_EXPERT_GRID
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 11
    call    dispatch_kernel
    mark expert_math
    jmp     .pf_moe_sum

.pf_moe_cached:
    ; One wave owns its experts for gate_up, the activation quant, and down.
    ; A long prompt keeps specialists used by at most 32 tokens on the main
    ; computer, in batches of 8. Busier misses are copied into an empty or
    ; temporary seat while the seated specialists are still working.
    mov     rdi, r12
    mov     esi, r13d
    extern expert_cpu_submit
    extern expert_cpu_finish
    call    expert_cache_begin_prefill
    test    eax, eax
    jz      .pf_moe_sum
    call    expert_cpu_submit
    extern  expert_cache_arm_overlap
    call    expert_cache_arm_overlap
    extern  expert_cache_prefer_resident
    call    expert_cache_prefer_resident
    mark    expert_conversion
    PT_CALL prefill_timing_begin_waves

.pf_fused_wave:
    call    expert_cache_next_prefill_wave
    test    eax, eax
    jz      .pf_moe_sum
    mov     ebx, eax
    mark    expert_upload
%ifdef MOE_ACCOUNT
    mov     rdi, [rel g_stream]
    mov     esi, MoeCard.math_ns
    call    moe_gpu_start
%endif

    mov     rdi, r12
    call    expert_cache_gate_up_ptrs
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     rax, [rel g_d_pf_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_pf_moe_tasks]
    mov     [rel g_kargs + 32], rax
    mov     rax, [rel g_d_pf_moe_tok_idx]
    mov     [rel g_kargs + 40], rax
    mov     rax, [rel g_d_pf_moe_act]
    mov     [rel g_kargs + 48], rax
    mov     eax, [rel g_cfg_moe_inter]
    mov     [rel g_kargs + 56], eax
    mov     ecx, [rel g_cfg_hidden]
    shr     ecx, 5
    mov     [rel g_kargs + 64], ecx
    mov     ecx, [rel g_pf_B]
    mov     [rel g_kargs + 72], ecx
    mov     rdi, [rel fn_moe_gu_tc]
    lea     esi, [eax + 63]
    shr     esi, 6
    mov     edx, ebx
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 10
    call    dispatch_kernel

    ; This wave wrote a subset of the sorted rows. Convert those rows only.
    ; The full prompt length stays the pitch so down reads the same slots.
    mov     rdi, [rel g_d_pf_moe_act]
    mov     rsi, [rel g_d_pf_moe_xq]
    mov     rdx, [rel g_d_pf_moe_xmeta]
    mov     rcx, [rel g_d_pf_moe_tasks]
    mov     r8d, [rel g_pf_B]
    imul    r8d, [rel g_cfg_topk]
    mov     r9d, [rel g_cfg_moe_inter]
    shr     r9d, 5
    mov     r10d, ebx
    call    run_quant_q8_wave
    call    .launch_pf_dn_wave
%ifdef MOE_ACCOUNT
    mov     rdi, [rel g_stream]
    call    moe_gpu_end
%endif
    mark    expert_math
    jmp     .pf_fused_wave

.launch_pf_dn_wave:
    mov     rdi, r12
    call    expert_cache_down_ptrs
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     rax, [rel g_d_pf_moe_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_moe_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_pf_moe_tasks]
    mov     [rel g_kargs + 32], rax
    mov     rax, [rel g_d_pf_router]
    mov     [rel g_kargs + 40], rax
    mov     rax, [rel g_d_pf_moe_sorted_w]
    mov     [rel g_kargs + 48], rax
    mov     rax, [rel g_d_pf_qkv]
    mov     [rel g_kargs + 56], rax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 64], eax
    mov     ecx, [rel g_cfg_moe_inter]
    shr     ecx, 5
    mov     [rel g_kargs + 72], ecx
    mov     ecx, [rel g_pf_B]
    imul    ecx, [rel g_cfg_topk]
    mov     [rel g_kargs + 80], ecx
    mov     rdi, [rel fn_moe_dn_tc]
    lea     esi, [eax + 63]
    shr     esi, 6
    mov     edx, ebx
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 11
    jmp     dispatch_kernel

.pf_moe_sum:
    PT_CALL prefill_timing_end_waves
    call    expert_cpu_finish

    mov     rax, [rel g_d_pf_qkv]
    mov     [rel g_kargs], rax
    mov     rax, [rel g_d_pf_y]
    mov     [rel g_kargs + 8], rax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 16], eax
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     eax, [rel g_cfg_topk]
    mov     [rel g_kargs + 24], eax
    mov     rdi, [rel fn_sum]
    mov     edx, [rel g_pf_B]
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 4
    call    dispatch_kernel
    mark expert_down

    ; Shared Expert + Sigmoid Gate (reuses g_d_pf_xq/g_d_pf_xmeta of g_d_pf_x)
    mov     rdi, [r12 + LD_SH_GATE_UP_WQ]
    mov     rsi, [r12 + LD_SH_GATE_UP_WS]
    mov     rcx, [rel g_d_pf_sh_gu]
    mov     r8d, [rel g_cfg_sh_inter]
    shl     r8d, 1
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemm_q4_tc_preq

    mov     rax, [rel g_d_pf_sh_gu]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_sh_act]
    mov     [rel g_kargs + 8], rax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 16], edx
    mov     eax, [rel g_cfg_sh_inter]
    mov     [rel g_kargs + 24], eax
    mov     rdi, [rel fn_swiglu_b]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 4
    call    dispatch_kernel

    mov     rdi, [r12 + LD_SH_DOWN_WQ]
    mov     rsi, [r12 + LD_SH_DOWN_WS]
    mov     rdx, [rel g_d_pf_sh_act]
    mov     rcx, [rel g_d_pf_sh_out]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, [rel g_cfg_sh_inter]
    call    run_gemm_q4_tc

    mov     rdi, [r12 + LD_SH_GATE_W]
    mov     rsi, [rel g_d_pf_x]
    mov     rdx, [rel g_d_pf_sh_glogit]
    mov     ecx, 1
    mov     r8d, [rel g_cfg_hidden]
    call    run_gemm_f32_b

    mov     rax, [rel g_d_pf_sh_out]
    call    run_hc_inject_shared_b
.moe_done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; rdi=layer_desc, esi=layer. Router IDs are already in the prefill rows.
; Each token then runs the same decode expert, shared-expert, and inject math.
moe_serial_verify_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    mov     r12, rdi
    mov     ebp, esi
    mov     rax, [rel g_d_h]
    mov     [rsp + 8], rax
    mov     rax, [rel g_d_x]
    mov     [rsp + 16], rax
    mov     rax, [rel g_d_y]
    mov     [rsp + 24], rax
    mov     rax, [rel g_d_hc_inj]
    mov     [rsp + 32], rax
    mov     rax, [rel g_d_exp_ids]
    mov     [rsp + 40], rax
    mov     rax, [rel g_d_exp_w]
    mov     [rsp + 48], rax
    xor     r15d, r15d
.row:
    cmp     r15d, [rel g_pf_B]
    jae     .restore
    mov     eax, r15d
    imul    eax, [rel g_cfg_hidden]
    mov     rdx, [rel g_d_pf_x]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_x], rdx
    mov     rdx, [rel g_d_pf_y]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_y], rdx
    mov     eax, r15d
    imul    eax, [rel g_cfg_hc_d]
    mov     rdx, [rel g_d_pf_h]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_h], rdx
    mov     eax, r15d
    imul    eax, [rel g_cfg_hc]
    mov     rdx, [rel g_d_pf_hc_inj]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_hc_inj], rdx
    mov     eax, r15d
    imul    eax, [rel g_cfg_topk]
    mov     rdx, [rel g_d_pf_exp_ids]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_exp_ids], rdx
    mov     rdx, [rel g_d_pf_exp_w]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_exp_w], rdx

    mov     rdi, [r12 + LD_MOE_ROUTER]
    mov     rsi, [rel g_d_x]
    mov     rdx, [rel g_d_router]
    mov     ecx, [rel g_cfg_nexp]
    mov     r8d, [rel g_cfg_hidden]
    call    run_gemv_f32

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

    mov     rdi, [rel g_d_x]
    mov     rsi, [rel g_d_xq]
    mov     rdx, [rel g_d_xmeta]
    mov     ecx, [rel g_cfg_hidden]
    shr     ecx, 5
    call    run_quant_q8

    mov     rdi, r12
    mov     esi, ebp
    call    expert_cache_prepare_decode
    mov     r13, rax
    mov     edi, [rel g_cfg_topk]
    call    run_routed_experts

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

    mov     rdi, [r12 + LD_SH_DOWN_WQ]
    mov     rsi, [r12 + LD_SH_DOWN_WS]
    mov     rdx, [rel g_d_sh_act]
    mov     rcx, [rel g_d_sh_out]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, [rel g_cfg_sh_inter]
    call    run_gemv_q4

    mov     rdi, [r12 + LD_SH_GATE_W]
    mov     rsi, [rel g_d_x]
    mov     rdx, [rel g_d_sh_glogit]
    mov     ecx, 1
    mov     r8d, [rel g_cfg_hidden]
    call    run_gemv_f32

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
    inc     r15d
    jmp     .row
.restore:
    mov     rax, [rsp + 8]
    mov     [rel g_d_h], rax
    mov     rax, [rsp + 16]
    mov     [rel g_d_x], rax
    mov     rax, [rsp + 24]
    mov     [rel g_d_y], rax
    mov     rax, [rsp + 32]
    mov     [rel g_d_hc_inj], rax
    mov     rax, [rsp + 40]
    mov     [rel g_d_exp_ids], rax
    mov     rax, [rsp + 48]
    mov     [rel g_d_exp_w], rax
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; rdi=layer_desc, rsi=full_idx. One decode attention step per verify row.
full_attn_serial_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    mov     r12, rdi
    mov     ebp, esi
    mov     rax, [rel g_d_x]
    mov     [rsp + 8], rax
    mov     rax, [rel g_d_y]
    mov     [rsp + 16], rax
    mov     r14d, [rel g_cfg_nheads]
    imul    r14d, [rel g_cfg_head_dim]
    mov     r15d, [rel g_cfg_nkvh]
    imul    r15d, [rel g_cfg_head_dim]
    xor     ebx, ebx
.row:
    cmp     ebx, [rel g_pf_B]
    jae     .restore
    mov     eax, ebx
    imul    eax, [rel g_cfg_hidden]
    mov     rdx, [rel g_d_pf_x]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_x], rdx
    mov     rdx, [rel g_d_pf_y]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_y], rdx
    mov     eax, [rel g_pf_start_pos]
    add     eax, ebx
    mov     [rel g_pos_host], eax
    ; Each row keeps its own host slot until the stream copy finishes.
    mov     [rsp + 32 + rbx * 4], eax
    mov     rdi, [rel g_d_pos]
    lea     rsi, [rsp + 32 + rbx * 4]
    mov     edx, 4
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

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

    cmp     dword [rel g_cfg_idx_hd], 0
    je      .skip_qsa
    cmp     qword [r12 + LD_ATTN_A7], 0
    je      .skip_qsa
    mov     rax, [rel g_model_base]
    add     rax, [rax + Q4H_OFF_GPU_SLAB]
    add     rax, [r12 + LD_ATTN_A7]
    mov     r13, rax
    mov     rdi, [r13 + QSA_IDX_QK_WQ]
    mov     rsi, [r13 + QSA_IDX_QK_WS]
    mov     rcx, [rel g_d_idx_qk]
    mov     r8d, [rel g_cfg_idx_nh]
    add     r8d, [rel g_cfg_idx_kvh]
    imul    r8d, [rel g_cfg_idx_hd]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4_preq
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
    mov     eax, ebp
    imul    rax, [rel g_idx_tail_stride]
    add     rax, [rel g_d_idx_tails]
    mov     [rel g_kargs + 32], rax
    mov     eax, ebp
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
    mov     rax, [rel g_d_idx_q]
    mov     [rel g_kargs + 0], rax
    mov     eax, ebp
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
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 4
    call    dispatch_kernel
.skip_qsa:
    mov     rdi, [rel g_d_k]
    mov     rsi, [r12 + LD_ATTN_A6]
    mov     rdx, [rel g_d_k]
    mov     ecx, [rel g_cfg_nkvh]
    mov     r8d, [rel g_cfg_head_dim]
    mov     r9d, 1
    call    run_rmsnorm
    mov     rax, [rel g_d_qg]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r12 + LD_ATTN_A5]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_k]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_v]
    mov     [rel g_kargs + 24], rax
    mov     eax, ebp
    imul    rax, [rel g_kvq_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_kq_caches]
    add     rcx, [rel g_d_vq_caches]
    mov     [rel g_kargs + 32], rax
    mov     [rel g_kargs + 48], rcx
    mov     eax, ebp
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
    mov     rax, [rel g_d_q]
    mov     [rel g_kargs + 0], rax
    mov     eax, ebp
    imul    rax, [rel g_kvq_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_kq_caches]
    add     rcx, [rel g_d_vq_caches]
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 24], rcx
    mov     eax, ebp
    imul    rax, [rel g_kvs_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_ks_caches]
    add     rcx, [rel g_d_vs_caches]
    mov     [rel g_kargs + 16], rax
    mov     [rel g_kargs + 32], rcx
    xor     eax, eax
    cmp     dword [rel g_cfg_idx_hd], 0
    je      .no_topk
    cmp     qword [r12 + LD_ATTN_A7], 0
    je      .no_topk
    mov     rax, [rel g_d_idx_topk_groups]
.no_topk:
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
    mov     rdi, [r12 + LD_ATTN_A3]
    mov     rsi, [r12 + LD_ATTN_A4]
    mov     rdx, [rel g_d_attn_out]
    mov     rcx, [rel g_d_y]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, r14d
    call    run_gemv_q4
    inc     ebx
    jmp     .row
.restore:
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    mov     rax, [rsp + 8]
    mov     [rel g_d_x], rax
    mov     rax, [rsp + 16]
    mov     [rel g_d_y], rax
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void engine_prefill_chunk(const uint32 *tok_ids, uint32 start_pos, uint32 chunk_len)
; Alias: qwen4_prefill_chunk
; Processes chunk_len (1..PF_MAX_B) prompt tokens in parallel with Tensor Core
; Q4_0 x Q8_0 GEMM, chunked DeltaNet, and Q4_0 GQA + QSA indexing.
; ----------------------------------------------------------------------------
engine_prefill_chunk:
qwen4_prefill_chunk:
    test    edx, edx
    jnz     .non_empty
    ret
.non_empty:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40             ; 6*8 + 8 + 40 = 96 (16B aligned)

    mov     [rsp + 0], rdi      ; tok_ids
    mov     [rel g_pf_start_pos], esi
    mov     [rel g_pf_B], edx
    extern expert_ram_begin_prefill
    call    expert_ram_begin_prefill
    mov     qword [rsp + 8], 0  ; lin_idx
    mov     qword [rsp + 16], 0 ; full_idx
    cmp     byte [rel pf_profile], 0
    je      .stage_input
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_dual_gpu], 0
    je      .single_sample
    jmp     .sample
.single_sample:
%endif
    cmp     esi, 49152
    jne     .stage_input
.sample:
    mov     byte [rel pf_active], 1
    call    sys_clock_ns
    mov     [rel pf_start], rax
.stage_input:
    mov     rdi, [rsp]
    call    prefill_stage_inputs
    jmp     prefill_start_layers

; Stage in chronological order: the PLE lookup advances the token history.
; The caller installs B, start, and both destination pointers.
global prefill_stage_inputs
prefill_stage_inputs:
    push    rbx
    sub     rsp, 32
    mov     [rsp], rdi
    PT_ENTER PT_INPUT
    ; 1. Stage host FP32 embeddings + PLE embeddings for b = 0..B-1
    xor     ebx, ebx            ; b = 0
.stage_lp:
    cmp     ebx, [rel g_pf_B]
    jge     .stage_up

    mov     rax, [rsp + 0]
    mov     eax, [rax + rbx * 4] ; tok = tok_ids[b]
    mov     [rsp + 24], eax

    mov     edi, eax
    mov     eax, [rel g_cfg_hc_d]
    imul    rax, rbx
    mov     rsi, [rel g_host_pf_h]
    lea     rsi, [rsi + rax*4]
    mov     edx, [rel g_pf_start_pos]
    add     edx, ebx
    call    stage_embedding

.next_stage:
    inc     ebx
    jmp     .stage_lp

.stage_up:
    cmp     qword [rel g_ple_base], 0
    je      .stage_timed
    extern ple_stage_batch
    extern prefill_yield_call4
    mov     rdi, [rsp + 0]
    mov     esi, [rel g_pf_B]
    mov     rdx, [rel g_host_pf_ple]
    mov     ecx, [rel g_cfg_hidden]
    lea     r8, [rel ple_stage_batch]
    call    prefill_yield_call4

.stage_timed:
    cmp     byte [rel pf_active], 0
    je      .upload
    call    sys_clock_ns
    sub     rax, [rel pf_start]
    cvtsi2sd xmm0, rax
    divsd   xmm0, [rel pf_scale]
    movsd   [rel pf_totals], xmm0
    mark host_input
.upload:
    mov     rdi, [rel g_d_pf_h]
    mov     rsi, [rel g_host_pf_h]
    mov     edx, [rel g_pf_B]
    imul    edx, [rel g_cfg_hc_d]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

    cmp     qword [rel g_ple_base], 0
    je      .start_layers
    mov     rdi, [rel g_d_pf_ple_emb]
    mov     rsi, [rel g_host_pf_ple]
    mov     edx, [rel g_pf_B]
    imul    edx, [rel g_cfg_hidden]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

.start_layers:
    ; Release the pinned inputs before the CPU stages the next chunk.
    extern prefill_yield_sync
    mov     rdi, [rel g_stream]
    call    prefill_yield_sync
    mark upload
    add     rsp, 32
    pop     rbx
    ret

prefill_start_layers:
%ifdef MODEL_DUAL_GPU
    extern prefill_run_windows
    extern prefill_dump_residual
    extern g_pf_seen_lin
    extern g_pf_seen_full
    extern g_pf_pipeline
    extern g_pf_force_serial
    extern g_pf_skip_restore
    extern g_pf_dump
    cmp     byte [rel g_dual_gpu], 0
    je      .serial_layers
    cmp     byte [rel g_pf_force_serial], 0
    jne     .serial_layers
    ; Splitting a host-backed chunk makes both windows upload the same
    ; overflow experts. Let the full chunk share one upload and one ranking.
    extern g_exp_gpu_keep
    cmp     dword [rel g_exp_gpu_keep], 0
    jne     .serial_layers
    cmp     dword [rel g_pf_B], 64
    jb      .serial_layers
    call    prefill_run_windows
    test    eax, eax
    jz      .serial_layers
    mov     byte [rel g_pf_skip_restore], 1
    jmp     prefill_chunk_finish
.serial_layers:
%endif
    mov     eax, [rel g_cfg_nlayers]
    mov     [rsp + 32], eax
    mov     dword [rsp + 24], 0
    xor     ebp, ebp
    jmp     layer_lp_common

layer_lp_common:
    cmp     ebp, [rsp + 32]
    jge     layer_lp_done
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_pf_pipeline], 0
    jne     .layer_body
    ; Flush each device's events before switching CUDA contexts.
    cmp     byte [rel pf_active], 0
    je      .maybe_dump
    cmp     ebp, [rel split_layer]
    jne     .select
    test    ebp, ebp
    jz      .select
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    call    pf_report
    mov     byte [rel pf_active], 1
.maybe_dump:
    cmp     byte [rel g_pf_dump], 0
    je      .select
    cmp     ebp, [rel split_layer]
    jne     .select
    test    ebp, ebp
    jz      .select
    cmp     byte [rel pf_active], 0
    jne     .split_copy
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
.split_copy:
    mov     rdi, [rel g_d_pf_h]
    mov     esi, [rel g_pf_B]
    xor     edx, edx
    call    prefill_dump_residual
.select:
%endif
    SELECT_LAYER_DEVICE
%ifdef MODEL_DUAL_GPU
    cmp     ebp, [rel split_layer]
    jne     .not_boundary
    test    ebp, ebp
    jz      .not_boundary
    mark host_input
.not_boundary:
%endif
%ifdef MODEL_Q2_GGUF
    extern peer_prefill_input, peer_bytes
    cmp     qword [rel peer_bytes], 0
    je      .have_input
    cmp     ebp, [rel split_layer]
    jne     .have_input
    ; GPU 1 keeps its own activation buffer once the dense slab is local.
    ; The split has to copy GPU 0's residual across or the second half
    ; runs on zeros.
    call    peer_prefill_input
.have_input:
%endif
.layer_body:
    PT_LAYER
    mov     eax, ebp
    imul    rax, LD_SIZE
    add     rax, [rel g_layer_descs]
    mov     r12, rax
    ; Start RAM readahead for this layer's likely experts while attention runs.
    extern expert_ram_prefetch_layer
    mov     rdi, r12
    mov     esi, ebp
    PT_INTERRUPT PT_BOOKKEEPING
    call    expert_ram_prefetch_layer
    PT_CALL prefill_timing_resume

    ; Optional PLE layer
    cmp     dword [r12 + LD_HAS_PLE], 0
    je      .do_attn_hc
    cmp     qword [rel g_ple_base], 0
    je      .do_attn_hc
    TAIL_SLAB sub
    call    pf_run_ple_layer
    TAIL_SLAB add
    mark ple

.do_attn_hc:
    TRACE_LAYER prefill, 'I', g_d_pf_h, [rel g_cfg_hc_d]
    mov     rdi, [r12 + LD_AHC_NORM]
    mov     rsi, [r12 + LD_AHC_DOWN_WQ]
    mov     rdx, [r12 + LD_AHC_DOWN_WS]
    mov     rcx, [r12 + LD_AHC_UP_WQ]
    mov     r8,  [r12 + LD_AHC_UP_WS]
    mov     r9,  [r12 + LD_AHC_INJECT]
    call    run_hc_mix_b
    TRACE_LAYER prefill, 'N', g_d_pf_x, [rel g_cfg_hidden]
    mark mix_weights

    cmp     dword [r12 + LD_LAYER_TYPE], LAYER_FULL_ATTN
    je      .do_full_attn

    ; --- Linear Attention (Gated DeltaNet) ---
    mov     eax, [rel g_cfg_linkh]
    imul    eax, [rel g_cfg_linhd]
    shl     eax, 1
    mov     ecx, [rel g_cfg_linvh]
    imul    ecx, [rel g_cfg_linhd]
    add     eax, ecx
    mov     r14d, eax           ; qkv_dim
    mov     r15d, ecx           ; v_dim

    mov     rdi, [r12 + LD_ATTN_A0_WQ]
    mov     rsi, [r12 + LD_ATTN_A0_WS]
    mov     rdx, [rel g_d_pf_x]
    mov     rcx, [rel g_d_pf_qkv]
    mov     r8d, r14d
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemm_q4_tc

    mov     rdi, [r12 + LD_ATTN_A1_WQ]
    mov     rsi, [r12 + LD_ATTN_A1_WS]
    mov     rcx, [rel g_d_pf_z]
    mov     r8d, r15d
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemm_q4_tc_preq
    mark projections

    mov     rdi, [r12 + LD_ATTN_A3]
    mov     rsi, [rel g_d_pf_x]
    mov     rdx, [rel g_d_pf_a]
    mov     ecx, [rel g_cfg_linvh]
    mov     r8d, [rel g_cfg_hidden]
    cmp     ecx, 32
    jne     .separate_controls
    cmp     r8d, 2048
    jne     .separate_controls
    cmp     byte [rel g_verify_serial_dense], 0
    jne     .separate_controls
    test    dword [rel g_pf_B], 3
    jnz     .separate_controls
    mov     r10, [rel g_d_slab]
    add     r10, [r12 + LD_ATTN_A4]
    mov     r11, [rel g_d_pf_b]
    call    run_gemm_f32_pair_b
    jmp     .controls_done
.separate_controls:
    call    run_gemm_f32_b

    mov     rdi, [r12 + LD_ATTN_A4]
    mov     rsi, [rel g_d_pf_x]
    mov     rdx, [rel g_d_pf_b]
    mov     ecx, [rel g_cfg_linvh]
    mov     r8d, [rel g_cfg_hidden]
    call    run_gemm_f32_b

    ; conv1d_silu_batched(qkv, cstate, w, qkv_conv, B, qkv_dim, convk, 1)
.controls_done:
    mark linear_gates
    TRACE_LAYER prefill, 'Q', g_d_pf_qkv, r14d
    TRACE_LAYER prefill, 'Z', g_d_pf_z, r15d
    TRACE_LAYER prefill, 'U', g_d_pf_a, [rel g_cfg_linvh]
    TRACE_LAYER prefill, 'V', g_d_pf_b, [rel g_cfg_linvh]
    mov     rax, [rel g_d_pf_qkv]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rsp + 8]      ; lin_idx
    imul    rax, [rel g_lin_cstate_stride]
    add     rax, [rel g_d_lin_cstates]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r12 + LD_ATTN_A5]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_qkv_conv]
    mov     [rel g_kargs + 24], rax
    mov     eax, [rel g_pf_B]
    mov     [rel g_kargs + 32], eax
    mov     [rel g_kargs + 40], r14d
    mov     eax, [rel g_cfg_convk]
    mov     [rel g_kargs + 48], eax
    mov     dword [rel g_kargs + 56], 1
    mov     rdi, [rel fn_conv1d_b]
    lea     esi, [r14d + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 8
    call    dispatch_kernel

    TRACE_LAYER prefill, 'C', g_d_pf_qkv_conv, r14d
    mov     rdi, r12
    mov     rsi, [rsp + 8]
    mov     edx, r14d
    mov     ecx, r15d
    call    pf_run_deltanet_chunks
    TRACE_LAYER prefill, 'D', g_d_pf_attn_out, r15d
    mark linear_attention

    ; Whole warps can pack the gated output directly for the projection.
    mov     rax, [rel g_d_pf_attn_out]
    mov     [rel g_kargs + 0], rax
    mov     rcx, [rel g_d_pf_z]
    mov     [rel g_kargs + 8], rcx
    mov     rcx, [rel g_d_slab]
    add     rcx, [r12 + LD_ATTN_A8]
    mov     [rel g_kargs + 16], rcx
    mov     [rel g_kargs + 24], rax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 32], edx
    mov     esi, [rel g_cfg_linvh]
    mov     [rel g_kargs + 40], esi
    mov     eax, [rel g_cfg_linhd]
    mov     [rel g_kargs + 48], eax
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 56], eax
    xor     eax, eax
    cmp     byte [rel g_verify_serial_dense], 0
    jne     .gated_fp32
    test    dword [rel g_cfg_linhd], 31
    jnz     .gated_fp32
    mov     rax, [rel g_d_pf_xq]
.gated_fp32:
    mov     [rel g_kargs + 64], rax
    mov     rax, [rel g_d_pf_xmeta]
    mov     [rel g_kargs + 72], rax
    mov     rdi, [rel fn_rmsnorm_g_b]
    ; esi = linvh, edx = B
    mov     ecx, 128
    mov     r8d, 1
    mov     r9d, 10
    call    dispatch_kernel

    mov     rdi, [r12 + LD_ATTN_A2_WQ]
    mov     rsi, [r12 + LD_ATTN_A2_WS]
    mov     rdx, [rel g_d_pf_attn_out]
    mov     rcx, [rel g_d_pf_y]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, r15d
    test    dword [rel g_cfg_linhd], 31
    jnz     .pack_separately
    cmp     byte [rel g_verify_serial_dense], 0
    jne     .pack_separately
    call    run_gemm_q4_tc_preq
    jmp     .linear_projected
.pack_separately:
    call    run_gemm_q4_tc
.linear_projected:
    inc     qword [rsp + 8]     ; lin_idx++
    jmp     .attn_inject

.do_full_attn:
    cmp     byte [rel g_verify_serial_dense], 0
    je      .batched_full_attn
    mov     rdi, r12
    mov     rsi, [rsp + 16]
    call    full_attn_serial_rows
    inc     qword [rsp + 16]
    jmp     .attn_inject
.batched_full_attn:
    ; --- Full GQA Attention + Q4_0 KV + QSA ---
    mov     r14d, [rel g_cfg_nheads]
    imul    r14d, [rel g_cfg_head_dim] ; q_dim
    mov     r15d, [rel g_cfg_nkvh]
    imul    r15d, [rel g_cfg_head_dim] ; kv_dim

    mov     rdi, [r12 + LD_ATTN_A0_WQ]
    mov     rsi, [r12 + LD_ATTN_A0_WS]
    mov     rdx, [rel g_d_pf_x]
    mov     rcx, [rel g_d_pf_qg]
    lea     r8d, [r14d * 2]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemm_q4_tc

    mov     rdi, [r12 + LD_ATTN_A1_WQ]
    mov     rsi, [r12 + LD_ATTN_A1_WS]
    mov     rcx, [rel g_d_pf_k]
    mov     r8d, r15d
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemm_q4_tc_preq

    mov     rdi, [r12 + LD_ATTN_A2_WQ]
    mov     rsi, [r12 + LD_ATTN_A2_WS]
    mov     rcx, [rel g_d_pf_v]
    mov     r8d, r15d
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemm_q4_tc_preq
    mark projections

    cmp     dword [rel g_cfg_idx_hd], 0
    je      .skip_pf_qsa
    cmp     qword [r12 + LD_ATTN_A7], 0
    je      .skip_pf_qsa
    mov     rdi, r12
    mov     rsi, [rsp + 16]
    call    pf_run_qsa_indexer
    mark selection
.skip_pf_qsa:

    ; In-place k_norm batched [B, nkvh, head_dim]
    mov     rdi, [rel g_d_pf_k]
    mov     rsi, [r12 + LD_ATTN_A6]
    mov     rdx, [rel g_d_pf_k]
    mov     ecx, [rel g_cfg_nkvh]
    mov     r8d, [rel g_cfg_head_dim]
    mov     r9d, 1
    call    run_rmsnorm_b

    ; rope_qnorm_kv_write_q4_batched (19 params)
    mov     rax, [rel g_d_pf_qg]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_slab]
    add     rax, [r12 + LD_ATTN_A5]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_k]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_v]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rsp + 16]     ; full_idx
    imul    rax, [rel g_kvq_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_kq_caches]
    add     rcx, [rel g_d_vq_caches]
    mov     [rel g_kargs + 32], rax
    mov     [rel g_kargs + 48], rcx
    mov     rax, [rsp + 16]
    imul    rax, [rel g_kvs_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_ks_caches]
    add     rcx, [rel g_d_vs_caches]
    mov     [rel g_kargs + 40], rax
    mov     [rel g_kargs + 56], rcx
    mov     rax, [rel g_d_pf_q]
    mov     [rel g_kargs + 64], rax
    mov     rax, [rel g_d_pf_gate]
    mov     [rel g_kargs + 72], rax
    mov     eax, [rel g_pf_start_pos]
    mov     [rel g_kargs + 80], eax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 88], edx
    mov     esi, [rel g_cfg_nheads]
    mov     [rel g_kargs + 96], esi
    mov     eax, [rel g_cfg_nkvh]
    mov     [rel g_kargs + 104], eax
    mov     eax, [rel g_cfg_head_dim]
    mov     [rel g_kargs + 112], eax
    mov     eax, [rel g_cfg_rope_dim]
    mov     [rel g_kargs + 120], eax
    mov     eax, [rel g_cfg_rope_theta]
    mov     [rel g_kargs + 128], eax
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 136], eax
    mov     rax, [rel g_d_mrope]
    mov     [rel g_kargs + 144], rax
    mov     rdi, [rel fn_rope_kv_b]
    ; esi = nheads, edx = B
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 19
    call    dispatch_kernel

    ; gqa_attention_q4_sparse_batched / gqa_flash_q4_sparse_tc (14 params)
    mov     rax, [rel g_d_pf_q]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_gate]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rsp + 16]
    imul    rax, [rel g_kvq_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_kq_caches]
    add     rcx, [rel g_d_vq_caches]
    mov     [rel g_kargs + 16], rax
    mov     [rel g_kargs + 32], rcx
    mov     rax, [rsp + 16]
    imul    rax, [rel g_kvs_layer_stride]
    mov     rcx, rax
    add     rax, [rel g_d_ks_caches]
    add     rcx, [rel g_d_vs_caches]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 40], rcx
    xor     eax, eax
    cmp     dword [rel g_cfg_idx_hd], 0
    je      .pf_gqa_no_topk
    cmp     qword [r12 + LD_ATTN_A7], 0
    je      .pf_gqa_no_topk
    mov     rax, [rel g_d_pf_idx_topk]
.pf_gqa_no_topk:
    mov     [rel g_kargs + 48], rax
    mov     rax, [rel g_d_pf_attn_out]
    mov     [rel g_kargs + 56], rax
    mov     eax, [rel g_pf_start_pos]
    mov     [rel g_kargs + 64], eax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 72], edx
    mov     esi, [rel g_cfg_nheads]
    mov     [rel g_kargs + 80], esi
    mov     eax, [rel g_cfg_nkvh]
    mov     [rel g_kargs + 88], eax
    mov     eax, [rel g_cfg_head_dim]
    mov     [rel g_kargs + 96], eax
    mov     eax, [rel g_cfg_idx_gbudget]
    mov     [rel g_kargs + 104], eax
    cmp     byte [rel pf_reference], 0
    jne     .pf_gqa_dp4a
    cmp     dword [rel g_cfg_idx_nh], 4
    jne     .pf_gqa_dp4a
    cmp     dword [rel g_cfg_idx_hd], 128
    jne     .pf_gqa_dp4a
    mov     eax, [rel g_cfg_nheads]
    test    eax, 3
    jnz     .pf_gqa_dp4a
    xor     edx, edx
    div     dword [rel g_cfg_nkvh]
    test    eax, 3
    jnz     .pf_gqa_dp4a
    cmp     dword [rel g_cfg_head_dim], 256
    ja      .pf_gqa_dp4a

    mov     rdi, [rel fn_gqa_flash_tc]
    mov     esi, [rel g_cfg_nheads]
    shr     esi, 2              ; gridX = nh / 4
    mov     edx, [rel g_pf_B]
    add     edx, 15
    shr     edx, 4              ; gridY = (B + 15) / 16
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 14
    call    dispatch_kernel
    jmp     .pf_gqa_done

.pf_gqa_dp4a:
    mov     rdi, [rel fn_gqa_q4_b]
    ; gridX = nkvh * ((nh / nkvh + 7) >> 3)
    mov     eax, [rel g_cfg_nheads]
    xor     edx, edx
    div     dword [rel g_cfg_nkvh]
    add     eax, 7
    shr     eax, 3
    imul    eax, [rel g_cfg_nkvh]
    mov     esi, eax
    mov     edx, [rel g_pf_B]
    mov     ecx, 32
    mov     r8d, 8
    mov     r9d, 14
    call    dispatch_kernel
.pf_gqa_done:
    mark full_attention

    mov     rdi, [r12 + LD_ATTN_A3]
    mov     rsi, [r12 + LD_ATTN_A4]
    mov     rdx, [rel g_d_pf_attn_out]
    mov     rcx, [rel g_d_pf_y]
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, r14d
    call    run_gemm_q4_tc
    inc     qword [rsp + 16]    ; full_idx++

.attn_inject:
    mark projections
    TRACE_LAYER prefill, 'Y', g_d_pf_y, [rel g_cfg_hidden]
    call    run_hc_inject_b
    TRACE_LAYER prefill, 'A', g_d_pf_h, [rel g_cfg_hc_d]
    mark mix_inject

    mov     rdi, [r12 + LD_MHC_NORM]
    mov     rsi, [r12 + LD_MHC_DOWN_WQ]
    mov     rdx, [r12 + LD_MHC_DOWN_WS]
    mov     rcx, [r12 + LD_MHC_UP_WQ]
    mov     r8,  [r12 + LD_MHC_UP_WS]
    mov     r9,  [r12 + LD_MHC_INJECT]
    call    run_hc_mix_b
    TRACE_LAYER prefill, 'M', g_d_pf_x, [rel g_cfg_hidden]
    mark mix_weights
    mov     rdi, r12
    mov     esi, ebp
    call    pf_run_moe_and_shared
    TRACE_LAYER prefill, 'E', g_d_pf_h, [rel g_cfg_hc_d]
    mark shared_and_merge

    ; Prefetch the next layer while this residual is still being merged.
    mov     eax, ebp
    inc     eax
    cmp     eax, [rsp + 32]
    jae     .no_next_ram
    imul    rax, LD_SIZE
    add     rax, [rel g_layer_descs]
    mov     rdi, rax
    mov     esi, ebp
    inc     esi
    PT_INTERRUPT PT_BOOKKEEPING
    call    expert_ram_prefetch_layer
    PT_CALL prefill_timing_resume
.no_next_ram:

    inc     ebp
    jmp     layer_lp_common

layer_lp_done:
    cmp     dword [rsp + 24], 0
    je      prefill_chunk_finish
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

prefill_chunk_finish:
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_pf_skip_restore], 0
    je      .report
    mov     byte [rel g_pf_skip_restore], 0
    jmp     .epilogue
.report:
%endif
    cmp     byte [rel pf_active], 0
    je      .final_dump
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    call    pf_report
.final_dump:
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_pf_dump], 0
    je      .pf_return
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    mov     rdi, [rel g_d_pf_h]
    mov     esi, [rel g_pf_B]
    mov     edx, 1
    call    prefill_dump_residual
%endif
.pf_return:
    RESTORE_PRIMARY
.epilogue:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void prefill_layer_range(uint32 begin, uint32 end, uint32 lin_base, uint32 full_base)
; Runs layers [begin, end) on the caller's installed device. The caller owns
; the residual pointer, the chunk length, and the stream.
global prefill_layer_range
prefill_layer_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
%ifdef MODEL_DUAL_GPU
    mov     [rel g_pf_seen_lin], edx
    mov     [rel g_pf_seen_full], ecx
%endif
    mov     eax, edx
    mov     [rsp + 8], rax
    mov     eax, ecx
    mov     [rsp + 16], rax
    mov     [rsp + 32], esi
    mov     dword [rsp + 24], 1
    mov     ebp, edi
    jmp     layer_lp_common
