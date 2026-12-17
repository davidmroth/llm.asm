; ============================================================================
; engine_state.inc — Shared state & compile-time profile defaults for CUDA MoE
; Included by memory_manager.asm, expert_cache.asm, ple.asm, and engine.asm.
; Each model directory provides model.inc on the NASM include path (-I./).
; ============================================================================

%ifndef SHARED_CUDA_ENGINE_STATE_INC
%define SHARED_CUDA_ENGINE_STATE_INC

%include "constants.inc"
%include "cuda_driver.inc"
%include "model_format.inc"
%include "model.inc"

%ifdef MODEL_DUAL_GPU
%macro SWAP_DEVICE_BLOCK 3
    lea     rdi, [rel %1]
    lea     rsi, [rel %3]
    mov     ecx, (%2 - %1) / 8
%%next:
    mov     rax, [rdi]
    mov     rdx, [rsi]
    mov     [rsi], rax
    mov     [rdi], rdx
    add     rdi, 8
    add     rsi, 8
    dec     ecx
    jnz     %%next
%endmacro
%endif

; --- Worker build flag normalization ---
%ifdef QWEN4_WORKER
    %ifndef ENGINE_WORKER
        %define ENGINE_WORKER 1
    %endif
%endif

; --- Compile-time specialization defaults (overridable in model.inc) ---
%ifndef MODEL_MAX_HIDDEN
    %define MODEL_MAX_HIDDEN        2048
%endif
%ifndef MODEL_MAX_HC_COUNT
    %define MODEL_MAX_HC_COUNT      4
%endif
%ifndef MODEL_MAX_HC_D
    %define MODEL_MAX_HC_D          (MODEL_MAX_HC_COUNT * MODEL_MAX_HIDDEN)
%endif
%ifndef MODEL_MAX_EXPERTS
    %define MODEL_MAX_EXPERTS       256
%endif
%ifndef MODEL_ROUTER_BLOCK
    %define MODEL_ROUTER_BLOCK      256
%endif
%ifndef MODEL_BUCKET_BLOCK
    %define MODEL_BUCKET_BLOCK      256
%endif
%ifndef MODEL_VISION_HIDDEN
    %define MODEL_VISION_HIDDEN     MODEL_MAX_HIDDEN
%endif
%ifndef MODEL_MAX_VISION_TOKENS
    %define MODEL_MAX_VISION_TOKENS 16384
%endif
%ifndef MODEL_MAX_Q8_BYTES
    %define MODEL_MAX_Q8_BYTES      16384
%endif
%ifndef MODEL_MAX_Q8_META_BYTES
    %define MODEL_MAX_Q8_META_BYTES 4096
%endif
%ifndef MODEL_EXPERT_CACHE_MODE
    %define MODEL_EXPERT_CACHE_MODE EXPERT_RESIDENT_SLAB
%endif

; Page-aligned host pinned DMA block size for [g_host_h, g_host_ple, pos, out_tok]
%define MODEL_HOST_DMA_USED         ((MODEL_MAX_HC_D * 4) + (MODEL_MAX_HIDDEN * 4) + 8)
%define MODEL_HOST_DMA_BYTES        ((MODEL_HOST_DMA_USED + 4095) & -4096)
%define MODEL_HOST_DMA_PAD          (MODEL_HOST_DMA_BYTES - MODEL_HOST_DMA_USED)

PF_UNIT             equ 1024
QSA_SUB_B           equ PF_UNIT / 16
SPLIT_K             equ 32

; --- Cross-module state owned by memory_manager.asm ---
%ifndef ENGINE_MEM_OWNER
extern g_engine_rt
extern g_q4_rt
extern g_ctx
extern g_model_base
extern g_model_size
extern g_embed_base
extern g_vision_count
extern g_vision_grids
extern g_vision_rows
extern g_layer_descs
extern g_ple_base
extern g_ple_size
extern g_ple_table

extern g_cfg_hidden
extern g_cfg_hc
extern g_cfg_hc_d
extern g_cfg_hc_lr
extern g_cfg_flags
extern g_cfg_nlayers
extern g_cfg_nheads
extern g_cfg_nkvh
extern g_cfg_head_dim
extern g_cfg_rope_dim
extern g_cfg_linkh
extern g_cfg_linvh
extern g_cfg_linhd
extern g_cfg_convk
extern g_cfg_nexp
extern g_cfg_topk
extern g_cfg_moe_inter
extern g_cfg_sh_inter
extern g_cfg_vocab
extern g_cfg_ple_idx
extern g_cfg_ple_convk
extern g_cfg_ple_dil
extern g_cfg_eos
extern g_cfg_max_seq
extern g_cfg_rms_eps
extern g_cfg_rope_theta
extern g_cfg_inv_hc
extern g_cfg_idx_nh
extern g_cfg_idx_kvh
extern g_cfg_idx_hd
extern g_cfg_idx_budget
extern g_cfg_idx_comp
extern g_cfg_idx_gbudget
extern g_cfg_n_lin_layers
extern g_cfg_n_full_layers

extern g_d_slab
extern g_slab_bytes
extern g_off_final_hc
extern g_off_lm_wq
extern g_off_lm_ws
extern g_off_ple_gpu

extern g_d_h
extern g_d_hnorm
extern g_d_hc_lr
extern g_d_hc_up
extern g_d_hc_inj
extern g_d_x
extern g_d_xq
extern g_d_xmeta
extern g_d_qkv
extern g_d_qkv_conv
extern g_d_z
extern g_d_a
extern g_d_b
extern g_d_qg
extern g_d_q
extern g_d_gate
extern g_d_k
extern g_d_v
extern g_d_attn_out
extern g_d_y
extern g_d_router
extern g_d_exp_ids
extern g_d_exp_w
extern g_d_moe_act
extern g_d_moe_xq
extern g_d_moe_xmeta
extern g_d_sh_gu
extern g_d_sh_act
extern g_d_sh_out
extern g_d_sh_glogit
extern g_d_ple_emb
extern g_d_ple_k
extern g_d_ple_kn
extern g_d_ple_qn
extern g_d_ple_v
extern g_d_ple_gated
extern g_d_ple_gnorm
extern g_d_ple_cout
extern g_d_ple_cstate
extern g_d_logits
extern g_d_out_tok
extern g_d_pos
extern g_d_mrope
extern g_host_mrope
extern g_d_gqa_part_o
extern g_d_gqa_part_ml

extern g_stream
extern g_graph_decode
extern g_graph_prefill

extern g_d_lin_cstates
extern g_d_lin_ssm
extern g_d_kq_caches
extern g_d_ks_caches
extern g_d_vq_caches
extern g_d_vs_caches
extern g_lin_cstate_stride
extern g_lin_ssm_stride
extern g_kvq_layer_stride
extern g_kvs_layer_stride

extern g_d_idx_qk
extern g_d_idx_q
extern g_d_idx_tails
extern g_d_idx_k_caches
extern g_d_idx_scores
extern g_d_idx_topk_groups
extern g_idx_k_layer_stride
extern g_idx_tail_stride
extern g_idx_max_groups

extern g_pf_capacity
extern g_pf_B
extern g_pf_start_pos
extern g_host_pf_h
extern g_host_pf_ple

extern g_d_pf_h
extern g_d_pf_hnorm
extern g_d_pf_hc_lr
extern g_d_pf_hc_inj
extern g_d_pf_x
extern g_d_pf_y
extern g_d_pf_xq
extern g_d_pf_xmeta
extern g_d_pf_qkv
extern g_d_pf_qkv_conv
extern g_d_pf_z
extern g_d_pf_attn_out
extern g_d_pf_k
extern g_d_pf_v
extern g_d_pf_a
extern g_d_pf_b
extern g_d_pf_ple_emb
extern g_d_pf_router
extern g_d_pf_exp_ids
extern g_d_pf_exp_w
extern g_d_pf_moe_tasks
extern g_d_pf_moe_tok_idx
extern g_d_pf_moe_sorted_w
extern g_d_pf_sh_act
extern g_d_pf_sh_out
extern g_d_pf_sh_glogit
extern g_d_pf_idx_qk
extern g_d_pf_idx_q
extern g_d_pf_idx_scores
extern g_d_pf_idx_topk

extern g_d_pf_hc_up
extern g_d_pf_qg
extern g_d_pf_q
extern g_d_pf_gate
extern g_d_pf_moe_act
extern g_d_pf_moe_xq
extern g_d_pf_moe_xmeta
extern g_d_pf_sh_gu
extern g_d_pf_ple_k
extern g_d_pf_ple_kn
extern g_d_pf_ple_qn
extern g_d_pf_ple_v
extern g_d_pf_ple_gated
extern g_d_pf_ple_gnorm
extern g_d_pf_ple_cout

extern g_host_h
extern g_host_ple
extern g_pos_host
extern g_out_tok_host
extern g_prev_tok1
extern g_prev_tok2
%endif

; --- Cross-module functions & state owned by expert_cache.asm ---
%ifndef ENGINE_EXP_OWNER
extern g_expert_cache_mode
extern g_expert_cache_budget_mb
extern g_expert_cache_slots
extern g_expert_cache_total
extern g_expert_cache_bytes
extern g_expert_cache_hits
extern g_expert_cache_misses
extern expert_cache_init
extern expert_cache_gate_up_ptrs
extern expert_cache_down_ptrs
extern expert_cache_prepare_decode
extern expert_cache_begin_prefill
extern expert_cache_rewind_prefill
extern expert_cache_next_prefill_wave
%endif

; --- Cross-module functions owned by ple.asm ---
%ifndef ENGINE_PLE_OWNER
extern stage_embedding
extern host_lookup_ple_into
extern host_lookup_ple
%endif

; --- Cross-module functions owned by engine.asm ---
%ifndef ENGINE_CORE_OWNER
extern engine_load_kernels
extern engine_capture_graphs
extern pf_reference
%endif

%endif
