; ============================================================================
; memory_manager.asm — Model Loader, VRAM/Host Allocator & Recurrent State Mgr
;
; Single responsibility:
;   - Host mmap of .asmbin + optional .ple.bin and header metadata unpacking
;   - GPU permanent weight slab upload and dynamic VRAM prefill chunk sizing
;   - Single-token decode & batched prefill device scratch / pinned DMA buffers
;   - Worker recurrent/KV state reset, prefix checkpointing & live snapshotting
; ============================================================================

bits 64
default rel

%define ENGINE_MEM_OWNER 1
%include "engine_state.inc"

extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_exit_group
extern write_cstr
extern write_u64

extern cuda_init_device
extern cuda_alloc
extern cuda_memset_zero
extern cuda_memset_zero_async
extern cuda_free
extern cuda_host_register
extern cuda_host_unregister
extern sys_munmap
extern cuda_htod
extern cuda_sync
extern cuda_stream_create
extern cuMemcpyDtoDAsync_v2, cuda_check_or_die
extern cuda_stream_sync
extern cuda_free_bytes
extern cuda_sync
extern expert_cache_release
extern expertCache_bind
extern expertCache_arm
extern expertCache_save
extern expertCache_drop_live
extern prefill_chunk_limit_for
extern engine_capture_graphs
extern g_expert_cache_slots
extern g_expert_cache_bytes
%ifdef PREFILL_PAIR
extern prefill_pair_release
extern prefill_pair_reserve
%endif
%ifdef PREFILL_layered
extern release_handoff
%endif
%ifdef MODEL_DUAL_GPU
extern set_device_context
extern swap_device
extern switch_device
extern peer_rt
extern pf_installed
%endif

section .rodata
err_open_model:     db "[ERR] Failed to open model .asmbin", 10, 0
err_bad_magic:      db "[ERR] Invalid .asmbin v3 magic/version", 10, 0
err_open_ple:       db "[ERR] Failed to open .ple.bin", 10, 0
msg_pf_chunk:       db "Prefill chunk  : ", 0
msg_pf_nl:          db 10, 0

align 4
f32_one:            dd 1.0

section .bss
alignb 16

; --- CUDA Runtime & Shared Tokenizer Context ---
global g_engine_rt
global g_q4_rt
global g_ctx
g_engine_rt:
g_q4_rt:            resb CU_RT_SIZE
g_ctx:              resb CTX_SIZE

; --- Host mmap & Model Config ---
global g_model_base, g_model_size, g_embed_base
global g_vision_count, g_vision_grids, g_vision_rows
global g_layer_descs, g_ple_base, g_ple_size, g_ple_table
g_model_base:       resq 1
g_model_size:       resq 1
g_embed_base:       resq 1
g_vision_count:     resd 1
g_vision_grids:     resd 8 * 3      ; first pad position, merged height, width
alignb 32
g_vision_rows:      resw MODEL_MAX_VISION_TOKENS * MODEL_VISION_HIDDEN
g_layer_descs:      resq 1
g_ple_base:         resq 1
g_ple_size:         resq 1
g_ple_table:        resq 1

global g_cfg_hidden, g_cfg_hc, g_cfg_hc_d, g_cfg_hc_lr
global g_cfg_nlayers, g_cfg_nheads, g_cfg_nkvh, g_cfg_head_dim, g_cfg_rope_dim
global g_cfg_linkh, g_cfg_linvh, g_cfg_linhd, g_cfg_convk
global g_cfg_nexp, g_cfg_topk, g_cfg_moe_inter, g_cfg_sh_inter
global g_cfg_vocab, g_cfg_ple_idx, g_cfg_ple_convk, g_cfg_ple_dil
global g_cfg_eos, g_cfg_max_seq, g_cfg_rms_eps, g_cfg_rope_theta, g_cfg_inv_hc, g_cfg_flags
global g_cfg_idx_nh, g_cfg_idx_kvh, g_cfg_idx_hd, g_cfg_idx_budget
global g_cfg_idx_comp, g_cfg_idx_gbudget, g_cfg_n_lin_layers, g_cfg_n_full_layers
g_cfg_hidden:       resd 1
g_cfg_hc:           resd 1
g_cfg_hc_d:         resd 1
g_cfg_hc_lr:        resd 1
g_cfg_nlayers:      resd 1
g_cfg_nheads:       resd 1
g_cfg_nkvh:         resd 1
g_cfg_head_dim:     resd 1
g_cfg_rope_dim:     resd 1
g_cfg_linkh:        resd 1
g_cfg_linvh:        resd 1
g_cfg_linhd:        resd 1
g_cfg_convk:        resd 1
g_cfg_nexp:         resd 1
g_cfg_topk:         resd 1
g_cfg_moe_inter:    resd 1
g_cfg_sh_inter:     resd 1
g_cfg_vocab:        resd 1
g_cfg_ple_idx:      resd 1
g_cfg_ple_convk:    resd 1
g_cfg_ple_dil:      resd 1
g_cfg_eos:          resd 1
g_cfg_max_seq:      resd 1
g_cfg_rms_eps:      resd 1
g_cfg_rope_theta:   resd 1
g_cfg_inv_hc:       resd 1
g_cfg_flags:        resd 1
g_cfg_idx_nh:       resd 1
g_cfg_idx_kvh:      resd 1
g_cfg_idx_hd:       resd 1
g_cfg_idx_budget:   resd 1
g_cfg_idx_comp:     resd 1
g_cfg_idx_gbudget:  resd 1
g_cfg_n_lin_layers: resd 1
g_cfg_n_full_layers: resd 1

; --- GPU Weight Slab & Descriptors ---
global g_d_slab, g_slab_bytes, g_off_final_hc, g_off_lm_wq, g_off_lm_ws, g_off_ple_gpu
g_d_slab:           resq 1
g_slab_bytes:       resq 1
g_off_final_hc:     resq 1
g_off_lm_wq:        resq 1
g_off_lm_ws:        resq 1
g_off_ple_gpu:      resq 1

; --- GPU Scratch & Persistent State Pointers ---
global g_d_h, g_d_hnorm, g_d_hc_lr, g_d_hc_up, g_d_hc_inj
global g_d_x, g_d_xq, g_d_xmeta, g_d_qkv, g_d_qkv_conv, g_d_z, g_d_a, g_d_b
global g_d_qg, g_d_q, g_d_gate, g_d_k, g_d_v, g_d_attn_out, g_d_y
global g_d_router, g_d_exp_ids, g_d_exp_w, g_d_moe_act, g_d_moe_xq, g_d_moe_xmeta
global g_d_sh_gu, g_d_sh_act, g_d_sh_out, g_d_sh_glogit
global g_d_ple_emb, g_d_ple_k, g_d_ple_kn, g_d_ple_qn, g_d_ple_v
global g_d_ple_gated, g_d_ple_gnorm, g_d_ple_cout, g_d_ple_cstate
global g_d_logits, g_d_out_tok, g_d_pos, g_d_mrope, g_host_mrope
global g_d_gqa_part_o, g_d_gqa_part_ml
g_d_h:              resq 1
g_d_hnorm:          resq 1
g_d_hc_lr:          resq 1
g_d_hc_up:          resq 1
g_d_hc_inj:         resq 1
g_d_x:              resq 1
g_d_xq:             resq 1
g_d_xmeta:          resq 1
g_d_qkv:            resq 1
g_d_qkv_conv:       resq 1
g_d_z:              resq 1
g_d_a:              resq 1
g_d_b:              resq 1
g_d_qg:             resq 1
g_d_q:              resq 1
g_d_gate:           resq 1
g_d_k:              resq 1
g_d_v:              resq 1
g_d_attn_out:       resq 1
g_d_y:              resq 1
g_d_router:         resq 1
g_d_exp_ids:        resq 1
g_d_exp_w:          resq 1
g_d_moe_act:        resq 1
g_d_moe_xq:         resq 1
g_d_moe_xmeta:      resq 1
g_d_sh_gu:          resq 1
g_d_sh_act:         resq 1
g_d_sh_out:         resq 1
g_d_sh_glogit:      resq 1
g_d_gqa_part_o:     resq 1
g_d_gqa_part_ml:    resq 1
g_d_idx_qk:         resq 1
g_d_idx_q:          resq 1
g_d_idx_scores:     resq 1
g_d_idx_topk_groups: resq 1
g_d_ple_emb:        resq 1
g_d_ple_k:          resq 1
g_d_ple_kn:         resq 1
g_d_ple_qn:         resq 1
g_d_ple_v:          resq 1
g_d_ple_gated:      resq 1
g_d_ple_gnorm:      resq 1
g_d_ple_cout:       resq 1
g_d_ple_cstate:     resq 1
g_d_logits:         resq 1
g_d_out_tok:        resq 1
g_d_pos:            resq 1
g_d_mrope:          resq 1
g_host_mrope:       resq 1

; CUDA stream & captured graphs (decode + prefill)
global g_stream, g_graph_decode, g_graph_prefill
g_stream:           resq 1
g_graph_decode:     resq 1
g_graph_prefill:    resq 1

; Persistent layer states
global g_d_lin_cstates, g_d_lin_ssm
global g_d_kq_caches, g_d_ks_caches, g_d_vq_caches, g_d_vs_caches
global g_lin_cstate_stride, g_lin_ssm_stride, g_kvq_layer_stride, g_kvs_layer_stride
g_d_lin_cstates:    resq 1
g_d_lin_ssm:        resq 1
g_d_kq_caches:      resq 1
g_d_ks_caches:      resq 1
g_d_vq_caches:      resq 1
g_d_vs_caches:      resq 1
g_lin_cstate_stride: resq 1
g_lin_ssm_stride:   resq 1
g_kvq_layer_stride: resq 1
g_kvs_layer_stride: resq 1
g_kvq_bytes:        resq 1
g_kvs_bytes:        resq 1
g_idx_k_bytes:      resq 1
g_idx_tail_bytes:   resq 1

; QSA Indexer scratch & compressed key cache
global g_d_idx_qk, g_d_idx_q, g_d_idx_tails, g_d_idx_k_caches
global g_d_idx_scores, g_d_idx_topk_groups
global g_idx_k_layer_stride, g_idx_tail_stride, g_idx_max_groups
g_d_idx_tails:      resq 1
g_d_idx_k_caches:   resq 1
g_idx_k_layer_stride: resq 1
g_idx_tail_stride:  resq 1
g_idx_max_groups:   resq 1

; Batched prefill state, host pinned staging & GPU scratch
global g_pf_capacity, g_pf_chunk_limit, g_pf_B, g_pf_start_pos, g_host_pf_h, g_host_pf_ple
g_pf_capacity:      resq 1
g_pf_chunk_limit:   resq 1
g_pf_B:             resd 1
g_pf_start_pos:     resd 1
g_host_pf_h:        resq 1
g_host_pf_ple:      resq 1
g_host_pf_h_bytes:  resq 1
g_host_pf_ple_bytes: resq 1

; Contiguous size table during init, replaced by device pointers.
global g_d_pf_h, g_d_pf_hnorm, g_d_pf_hc_lr, g_d_pf_hc_inj, g_d_pf_x, g_d_pf_y
global g_d_pf_xq, g_d_pf_xmeta, g_d_pf_qkv, g_d_pf_qkv_conv, g_d_pf_z, g_d_pf_attn_out
global g_d_pf_k, g_d_pf_v, g_d_pf_a, g_d_pf_b, g_d_pf_ple_emb, g_d_pf_router
global g_d_pf_exp_ids, g_d_pf_exp_w, g_d_pf_moe_tasks, g_d_pf_moe_tok_idx, g_d_pf_moe_sorted_w
global g_d_pf_sh_act, g_d_pf_sh_out, g_d_pf_sh_glogit
global g_d_pf_idx_qk, g_d_pf_idx_q, g_d_pf_idx_scores, g_d_pf_idx_topk
pf_scratch_begin:
g_d_pf_h:           resq 1
g_d_pf_hnorm:       resq 1
g_d_pf_hc_lr:       resq 1
g_d_pf_hc_inj:      resq 1
g_d_pf_x:           resq 1
g_d_pf_y:           resq 1
g_d_pf_xq:          resq 1
g_d_pf_xmeta:       resq 1
g_d_pf_qkv:         resq 1
g_d_pf_qkv_conv:    resq 1
g_d_pf_z:           resq 1
g_d_pf_attn_out:    resq 1
g_d_pf_k:           resq 1
g_d_pf_v:           resq 1
g_d_pf_a:           resq 1
g_d_pf_b:           resq 1
g_d_pf_ple_emb:     resq 1
%if (g_d_pf_ple_emb - pf_scratch_begin) != 128
%error ple scratch index drifted
%endif
g_d_pf_router:      resq 1
g_d_pf_exp_ids:     resq 1
g_d_pf_exp_w:       resq 1
g_d_pf_moe_tasks:   resq 1
g_d_pf_moe_tok_idx: resq 1
g_d_pf_moe_sorted_w: resq 1
g_d_pf_sh_act:      resq 1
g_d_pf_sh_out:      resq 1
g_d_pf_sh_glogit:   resq 1
g_d_pf_idx_qk:      resq 1
g_d_pf_idx_q:       resq 1
g_d_pf_idx_scores:  resq 1
g_d_pf_idx_topk:    resq 1
pf_scratch_end:

; Disjoint phase aliases into qkv / qkv_conv / z / attn_out / hnorm
global g_d_pf_hc_up, g_d_pf_qg, g_d_pf_q, g_d_pf_gate
global g_d_pf_moe_act, g_d_pf_moe_xq, g_d_pf_moe_xmeta, g_d_pf_sh_gu
global g_d_pf_ple_k, g_d_pf_ple_kn, g_d_pf_ple_qn, g_d_pf_ple_v
global g_d_pf_ple_gated, g_d_pf_ple_gnorm, g_d_pf_ple_cout
g_d_pf_hc_up:       resq 1
g_d_pf_qg:          resq 1
g_d_pf_q:           resq 1
g_d_pf_gate:        resq 1
g_d_pf_moe_act:     resq 1
g_d_pf_moe_xq:      resq 1
g_d_pf_moe_xmeta:   resq 1
g_d_pf_sh_gu:       resq 1
g_d_pf_ple_k:       resq 1
g_d_pf_ple_kn:      resq 1
g_d_pf_ple_qn:      resq 1
g_d_pf_ple_v:       resq 1
g_d_pf_ple_gated:   resq 1
g_d_pf_ple_gnorm:   resq 1
g_d_pf_ple_cout:    resq 1
%ifdef MODEL_DUAL_GPU
pf_alias_end:
global pf_alloc_bytes, peer_pf_base
pf_alloc_bytes:     resq 1
peer_pf_base:       resq 1
global peer_pf
peer_pf:            resb pf_alias_end - pf_scratch_begin
%ifdef MODEL_Q2_GGUF
peer_slab:          resq 1
peer_begin:         resq 1
global peer_bytes
peer_bytes:         resq 1
peer_kv:            resq 5
global peer_decode
peer_decode:        resb g_d_ple_emb - g_d_h
peer_ssm:           resq 1
peer_ssm_bytes:     resq 1
global tail_delta
tail_delta:         resq 1
extern g_q2_path
section .rodata
long_notice: db "Experimental 512K: 2x NTK RoPE scaling beyond native 256K", 10, 0
section .bss
%endif
extern g_dual_gpu
%endif

; Host scratch buffers (pinned page-aligned DMA block: MODEL_HOST_DMA_BYTES)
global g_host_h, g_host_ple, g_pos_host, g_out_tok_host, g_prev_tok1, g_prev_tok2
alignb 4096
g_host_h:           resd MODEL_MAX_HC_D
g_host_ple:         resd MODEL_MAX_HIDDEN
g_pos_host:         resd 1
g_out_tok_host:     resd 1
%if MODEL_HOST_DMA_PAD > 0
g_host_dma_pad:     resb MODEL_HOST_DMA_PAD
%endif
g_prev_tok1:        resq 1
g_prev_tok2:        resq 1

; A fresh prompt has no preceding tokens, even with the expert cache warm.
%macro RESET_PLE_HISTORY 0
    mov     eax, [rel g_cfg_eos]
    mov     [rel g_prev_tok1], rax
    mov     [rel g_prev_tok2], rax
%endmacro
g_statbuf:          resb STAT_SIZE

section .text
%ifdef ENGINE_WORKER
%include "vision_positions.inc"
%endif

global engine_init
global qwen4_init

; ----------------------------------------------------------------------------
; void engine_init(const char *model_path, const char *ple_path, uint32 max_seq)
; Alias: qwen4_init
; ----------------------------------------------------------------------------
engine_init:
qwen4_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24             ; 6*8 + 8 + 24 = 80 (16B aligned)
    mov     r12, rdi            ; model_path
    mov     r13, rsi            ; ple_path (nullable)
    mov     [rel g_cfg_max_seq], edx

    ; 1. Open & mmap .asmbin v3
    mov     rdi, r12
    call    sys_openat_ro
    test    rax, rax
    js      .err_model
    mov     rbx, rax            ; fd

    mov     rdi, rbx
    lea     rsi, [rel g_statbuf]
    call    sys_fstat
    mov     rax, [rel g_statbuf + STAT_ST_SIZE]
    mov     [rel g_model_size], rax
    mov     rdi, r12
    call    expertCache_bind
    mov     rax, [rel g_model_size]

    mov     rdi, rax
    mov     rsi, rbx
    call    sys_mmap_file
    mov     [rel g_model_base], rax
    mov     r14, rax            ; header ptr

    mov     rdi, rbx
    call    sys_close

    ; Validate magic & version
    cmp     dword [r14 + Q4H_MAGIC], Q4_MAGIC
    jne     .err_magic
    cmp     dword [r14 + Q4H_VERSION], Q4_VERSION
    jne     .err_magic

    ; Unpack header config
    mov     eax, [r14 + Q4H_HIDDEN_SIZE]
    mov     [rel g_cfg_hidden], eax
    mov     ecx, [r14 + Q4H_HC_COUNT]
    mov     [rel g_cfg_hc], ecx
    imul    eax, ecx
    mov     [rel g_cfg_hc_d], eax

    ; g_cfg_inv_hc = 1.0f / hc_count
    cvtsi2ss xmm0, ecx
    movss   xmm1, [rel f32_one]
    divss   xmm1, xmm0
    movss   [rel g_cfg_inv_hc], xmm1

    mov     eax, [r14 + Q4H_HC_LOWRANK]
    mov     [rel g_cfg_hc_lr], eax
    mov     eax, [r14 + Q4H_N_LAYERS]
    mov     [rel g_cfg_nlayers], eax
    mov     eax, [r14 + Q4H_N_HEADS]
    mov     [rel g_cfg_nheads], eax
    mov     eax, [r14 + Q4H_N_KV_HEADS]
    mov     [rel g_cfg_nkvh], eax
    mov     eax, [r14 + Q4H_HEAD_DIM]
    mov     [rel g_cfg_head_dim], eax
    mov     eax, [r14 + Q4H_ROPE_DIM]
    mov     [rel g_cfg_rope_dim], eax
    mov     eax, [r14 + Q4H_LIN_K_HEADS]
    mov     [rel g_cfg_linkh], eax
    mov     eax, [r14 + Q4H_LIN_V_HEADS]
    mov     [rel g_cfg_linvh], eax
    mov     eax, [r14 + Q4H_LIN_HEAD_DIM]
    mov     [rel g_cfg_linhd], eax
    mov     eax, [r14 + Q4H_LIN_CONV_K]
    mov     [rel g_cfg_convk], eax
    mov     eax, [r14 + Q4H_N_EXPERTS]
    mov     [rel g_cfg_nexp], eax
    mov     eax, [r14 + Q4H_TOP_K]
    mov     [rel g_cfg_topk], eax
    mov     eax, [r14 + Q4H_MOE_INTER]
    mov     [rel g_cfg_moe_inter], eax
    mov     eax, [r14 + Q4H_SHARED_INTER]
    mov     [rel g_cfg_sh_inter], eax
    mov     eax, [r14 + Q4H_VOCAB_SIZE]
    mov     [rel g_cfg_vocab], eax
    mov     eax, [r14 + Q4H_PLE_LAYER_IDX]
    mov     [rel g_cfg_ple_idx], eax
    mov     eax, [r14 + Q4H_PLE_CONV_K]
    mov     [rel g_cfg_ple_convk], eax
    mov     eax, [r14 + Q4H_PLE_DILATION]
    mov     [rel g_cfg_ple_dil], eax
    mov     eax, [r14 + Q4H_EOS_TOKEN_ID]
    mov     [rel g_cfg_eos], eax
    RESET_PLE_HISTORY
    mov     eax, [r14 + Q4H_RMS_EPS]
    mov     [rel g_cfg_rms_eps], eax
    mov     eax, [r14 + Q4H_ROPE_THETA]
    mov     [rel g_cfg_rope_theta], eax
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel g_q2_path], 0
    je      .native
    cmp     dword [rel g_cfg_max_seq], Q2_NATIVE_CTX
    jbe     .native
    ; Static NTK scaling: theta * 2^(64/(64-2)). Keep frequencies fixed
    ; for the entire session so a restored prefix has the same rotation.
    cmp     eax, __float32__(10000000.0)
    jne     .err_magic
    cmp     dword [rel g_cfg_rope_dim], 64
    jne     .err_magic
    mov     dword [rel g_cfg_rope_theta], __float32__(20452228.712025367)
    mov     edi, 2
    lea     rsi, [rel long_notice]
    call    write_cstr
.native:
%endif
    mov     eax, [r14 + Q4H_FLAGS]
    mov     [rel g_cfg_flags], eax

    ; QSA sparse indexer config (0 if older unpatched file)
    mov     eax, [r14 + Q4H_IDX_N_HEADS]
    mov     [rel g_cfg_idx_nh], eax
    mov     eax, [r14 + Q4H_IDX_KV_HEADS]
    mov     [rel g_cfg_idx_kvh], eax
    mov     eax, [r14 + Q4H_IDX_HEAD_DIM]
    mov     [rel g_cfg_idx_hd], eax
    mov     eax, [r14 + Q4H_IDX_BUDGET]
    mov     [rel g_cfg_idx_budget], eax
    mov     ecx, [r14 + Q4H_IDX_COMPRESS]
    mov     [rel g_cfg_idx_comp], ecx
    xor     edx, edx
    test    ecx, ecx
    jz      .idx_zero_gb
    div     ecx
    mov     edx, eax
.idx_zero_gb:
    mov     [rel g_cfg_idx_gbudget], edx

    mov     rax, [r14 + Q4H_OFF_EMBED]
    add     rax, r14
    mov     [rel g_embed_base], rax

    mov     rax, [r14 + Q4H_OFF_LAYER_DESC]
    add     rax, r14
    mov     [rel g_layer_descs], rax

    ; Count linear vs full attention layers for right-sized state allocation
    xor     ecx, ecx
    xor     r8d, r8d            ; lin_layers
    xor     r9d, r9d            ; full_layers
    mov     edx, [rel g_cfg_nlayers]
.cnt_layers:
    cmp     ecx, edx
    jge     .cnt_done
    mov     rsi, rcx
    imul    rsi, LD_SIZE
    cmp     dword [rax + rsi + LD_LAYER_TYPE], LAYER_FULL_ATTN
    je      .cnt_full
    inc     r8d
    jmp     .cnt_next
.cnt_full:
    inc     r9d
.cnt_next:
    inc     ecx
    jmp     .cnt_layers
.cnt_done:
    mov     [rel g_cfg_n_lin_layers], r8d
    mov     [rel g_cfg_n_full_layers], r9d

    mov     rax, [r14 + Q4H_OFF_FINAL_HC]
    mov     [rel g_off_final_hc], rax
    mov     rax, [r14 + Q4H_OFF_LM_HEAD_WQ]
    mov     [rel g_off_lm_wq], rax
    mov     rax, [r14 + Q4H_OFF_LM_HEAD_WS]
    mov     [rel g_off_lm_ws], rax
    mov     rax, [r14 + Q4H_OFF_PLE_GPU]
    mov     [rel g_off_ple_gpu], rax

    ; Populate shared g_ctx tokenizer pointers for shared/tokenizer.asm
    mov     rbx, [r14 + Q4H_OFF_TOKENIZER]
    add     rbx, r14            ; tok_hdr base
    lea     r15, [rel g_ctx]
    mov     rax, [rbx + TOKH_OFF_B2T]
    add     rax, rbx
    mov     [r15 + CTX_B2T_PTR], rax
    mov     rax, [rbx + TOKH_OFF_OFFSETS]
    add     rax, rbx
    mov     [r15 + CTX_TOK_OFFS_PTR], rax
    mov     rax, [rbx + TOKH_OFF_BYTES]
    add     rax, rbx
    mov     [r15 + CTX_TOK_BYTES_PTR], rax
    mov     rax, [rbx + TOKH_OFF_HT]
    add     rax, rbx
    mov     [r15 + CTX_HT_PTR], rax
    mov     eax, [r14 + Q4H_HT_MASK]
    mov     [r15 + CTX_HT_MASK], rax
    mov     eax, [r14 + Q4H_VOCAB_SIZE]
    mov     [r15 + CTX_VOCAB_SIZE], rax

    ; 2. Optional host-mmap PLE table
    test    r13, r13
    jz      .skip_ple
    mov     rdi, r13
    call    sys_openat_ro
    test    rax, rax
    js      .err_ple
    mov     rbx, rax
    mov     rdi, rbx
    lea     rsi, [rel g_statbuf]
    call    sys_fstat
    mov     rax, [rel g_statbuf + STAT_ST_SIZE]
    mov     [rel g_ple_size], rax
    mov     rdi, rax
    mov     rsi, rbx
    call    sys_mmap_file
    mov     [rel g_ple_base], rax
    mov     rdx, [rax + PLEH_TABLE_OFF]
    add     rdx, rax
    mov     [rel g_ple_table], rdx
    mov     rdi, rbx
    call    sys_close
.skip_ple:

    ; 3. Init GPU 0, pin host DMA staging block & load domain PTX modules
    lea     rdi, [rel g_engine_rt]
    xor     esi, esi
    call    cuda_init_device

    lea     rdi, [rel g_host_h]
    mov     rsi, MODEL_HOST_DMA_BYTES
    call    cuda_host_register

    call    engine_load_kernels

    ; 4. Upload GPU weight slab in 512 MiB chunks & initialize expert cache
    mov     rax, [r14 + Q4H_GPU_SLAB_BYTES]
%ifdef MODEL_Q2_GGUF
    ; Dual GPU keeps the second half of the dense slab on GPU 1. Leaving it
    ; on GPU 0 makes that card read projection, mixer, and router weights
    ; across the peer link.
    cmp     byte [rel g_dual_gpu], 0
    je      .slab_ready
    cmp     dword [rel g_cfg_nlayers], Q2_LAYERS
    jne     .err_magic
    cmp     dword [rel g_cfg_n_full_layers], 12
    jne     .err_magic
    cmp     dword [rel g_cfg_flags], Q4F_HOST_EXPERTS
    jne     .err_magic
    ; Flash Next stores contiguous layer weights, followed by PLE and head.
    mov     rcx, [rel g_layer_descs]
    mov     rdx, [rcx + (Q2_LAYERS / 2) * LD_SIZE + LD_AHC_NORM]
    mov     [rel peer_begin], rdx
    mov     rcx, [rel g_off_ple_gpu]
    test    rcx, rcx
    jz      .err_magic
    cmp     rcx, rax
    jae     .err_magic
    add     rcx, [r14 + Q4H_OFF_GPU_SLAB]
    mov     rcx, [r14 + rcx + PLE_GPU_KEY_WQ]
    cmp     rcx, rax
    jae     .err_magic
    sub     rcx, rdx
    jbe     .err_magic
    mov     [rel peer_bytes], rcx
    mov     [rel tail_delta], rcx
    sub     rax, rcx
.slab_ready:
%endif
    mov     [rel g_slab_bytes], rax
    mov     rdi, rax
    call    cuda_alloc
    mov     [rel g_d_slab], rax

    mov     rbx, [r14 + Q4H_OFF_GPU_SLAB]
    add     rbx, r14            ; host src
    mov     r12, rax            ; dev dst
    mov     r13, [rel g_slab_bytes] ; remaining
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel peer_bytes], 0
    je      .up_lp
    mov     rdx, [rel peer_begin]
    sub     r13, rdx
    add     rbx, rdx
    add     rbx, [rel peer_bytes]
    add     r12, rdx
    mov     rdi, rax
    mov     rsi, [r14 + Q4H_OFF_GPU_SLAB]
    add     rsi, r14
    call    cuda_htod
%endif
.up_lp:
    test    r13, r13
    jz      .up_done
    mov     rax, 0x20000000     ; 512 MiB chunk
    cmp     r13, rax
    cmovb   rax, r13
    mov     [rsp + 0], rax
    mov     rdi, r12
    mov     rsi, rbx
    mov     rdx, rax
    call    cuda_htod
    mov     rax, [rsp + 0]
    add     r12, rax
    add     rbx, rax
    sub     r13, rax
    jmp     .up_lp
.up_done:

    ; 5. Allocate GPU scratch & persistent state buffers
%assign reset_count 0
%assign prefix_count 0
%macro ALLOC_RECURRENT 2
    ALLOC_ZERO %1, %2
%ifdef ENGINE_WORKER
    mov     [rel prefix_table + prefix_count * 24 + 16], rax
    mov     rdi, [rel %2]
    mov     [rel prefix_table + prefix_count * 24], rdi
    mov     rdi, rax
    call    cuda_alloc
    mov     [rel prefix_table + prefix_count * 24 + 8], rax
    mov     rax, [rsp + 8]
    %assign prefix_count prefix_count + 1
%endif
%endmacro

%macro ZERO_STATE 0
    mov     [rel reset_table + reset_count * 16], rdi
    mov     [rel reset_table + reset_count * 16 + 8], rsi
    %assign reset_count reset_count + 1
    call    cuda_memset_zero
%endmacro

%macro ALLOC_ZERO 2
    mov     rdi, %1
%ifdef MODEL_Q2_GGUF
    ; Record transient buffer sizes until the peer context can allocate them.
    lea     rax, [rel %2]
    lea     rcx, [rel g_d_h]
    sub     rax, rcx
    cmp     rax, g_d_ple_emb - g_d_h
    jae     %%primary
    lea     rcx, [rel peer_decode]
    mov     [rcx + rax], rdi
%%primary:
%endif
    mov     [rsp + 8], rdi
    call    cuda_alloc
    mov     [rel %2], rax
    mov     rdi, rax
    mov     rsi, [rsp + 8]
    ZERO_STATE
    mov     rax, [rsp + 8]
%endmacro

    mov     eax, [rel g_cfg_hc_d]
    shl     rax, 2              ; hc_d * 4 bytes
    mov     r12, rax
    ALLOC_ZERO r12, g_d_h
    ALLOC_ZERO r12, g_d_hnorm
    ALLOC_ZERO r12, g_d_hc_up
    ALLOC_ZERO r12, g_d_ple_k
    ALLOC_ZERO r12, g_d_ple_kn
    ALLOC_ZERO r12, g_d_ple_qn
    ALLOC_ZERO r12, g_d_ple_gated
    ALLOC_ZERO r12, g_d_ple_gnorm
    ALLOC_ZERO r12, g_d_ple_cout

    ; PLE conv state: hc_d * (ple_convk - 1) * ple_dil * 4
    mov     eax, [rel g_cfg_ple_convk]
    dec     eax
    imul    eax, [rel g_cfg_ple_dil]
    imul    rax, r12
    ALLOC_RECURRENT rax, g_d_ple_cstate

    mov     eax, [rel g_cfg_hc_lr]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_hc_lr
    mov     eax, [rel g_cfg_hc]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_hc_inj

    mov     eax, [rel g_cfg_hidden]
    shl     rax, 2
    mov     r13, rax
    ALLOC_ZERO r13, g_d_x
    ALLOC_ZERO r13, g_d_y
    ALLOC_ZERO r13, g_d_sh_out
    ALLOC_ZERO r13, g_d_ple_emb
    ALLOC_ZERO r13, g_d_ple_v

    ; Max Q8 activation buffer
    ALLOC_ZERO MODEL_MAX_Q8_BYTES,      g_d_xq
    ALLOC_ZERO MODEL_MAX_Q8_META_BYTES, g_d_xmeta

    ; Linear & Full attention scratch
    mov     eax, [rel g_cfg_linkh]
    imul    eax, [rel g_cfg_linhd]
    shl     eax, 1
    mov     ecx, [rel g_cfg_linvh]
    imul    ecx, [rel g_cfg_linhd]
    add     eax, ecx            ; qkv_dim
    mov     r15, rax            ; save qkv_dim
    shl     rax, 2
    ALLOC_ZERO rax, g_d_qkv
    ALLOC_ZERO rax, g_d_qkv_conv

    mov     eax, [rel g_cfg_linvh]
    imul    eax, [rel g_cfg_linhd]
    mov     ecx, [rel g_cfg_nheads]
    imul    ecx, [rel g_cfg_head_dim]
    cmp     eax, ecx
    cmovb   eax, ecx            ; max(v_dim, nheads*head_dim)
    shl     rax, 2
    ALLOC_ZERO rax, g_d_z
    ALLOC_ZERO rax, g_d_attn_out
    ALLOC_ZERO rax, g_d_q
    ALLOC_ZERO rax, g_d_gate
    shl     rax, 1
    ALLOC_ZERO rax, g_d_qg

    mov     eax, [rel g_cfg_nkvh]
    imul    eax, [rel g_cfg_head_dim]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_k
    ALLOC_ZERO rax, g_d_v

    mov     eax, [rel g_cfg_linvh]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_a
    ALLOC_ZERO rax, g_d_b

    ; MoE + Shared expert scratch
    mov     eax, [rel g_cfg_nexp]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_router
    mov     eax, [rel g_cfg_topk]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_exp_ids
    ALLOC_ZERO rax, g_d_exp_w

    mov     eax, [rel g_cfg_topk]
    imul    eax, [rel g_cfg_moe_inter]
    mov     rbx, rax
    shl     rax, 2
    ALLOC_ZERO rax, g_d_moe_act
    ALLOC_ZERO rbx, g_d_moe_xq
    shr     rbx, 5
    shl     rbx, 3
    ALLOC_ZERO rbx, g_d_moe_xmeta

    mov     eax, [rel g_cfg_sh_inter]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_sh_act
    shl     rax, 1
    ALLOC_ZERO rax, g_d_sh_gu
    ALLOC_ZERO 16,  g_d_sh_glogit

    ; Logits + output token
    mov     eax, [rel g_cfg_vocab]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_logits
    ALLOC_ZERO 16,  g_d_out_tok

    ; Persistent per-layer states: right-sized for linear vs full attention layers
    mov     eax, [rel g_cfg_convk]
    dec     eax
    imul    rax, r15            ; qkv_dim * (convk - 1)
    shl     rax, 2
    mov     [rel g_lin_cstate_stride], rax
    mov     ecx, [rel g_cfg_n_lin_layers]
    imul    rax, rcx
    ALLOC_RECURRENT rax, g_d_lin_cstates

    mov     eax, [rel g_cfg_linhd]
    imul    eax, eax
    imul    eax, [rel g_cfg_linvh]
    shl     rax, 2
    mov     [rel g_lin_ssm_stride], rax
    mov     ecx, [rel g_cfg_n_lin_layers]
    imul    rax, rcx
    ALLOC_RECURRENT rax, g_d_lin_ssm

    ; Q4_0 KV caches (only for n_full_layers)
%macro KV_LAYER_COUNT 0
    mov     ecx, [rel g_cfg_n_full_layers]
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel g_q2_path], 0
    je      %%done
    shr     ecx, 1
%%done:
%endif
%endmacro
    mov     eax, [rel g_cfg_max_seq]
    mov     ecx, [rel g_cfg_nkvh]
    imul    rax, rcx
    mov     ecx, [rel g_cfg_head_dim]
    shr     ecx, 1
    imul    rax, rcx
    mov     [rel g_kvq_layer_stride], rax
    KV_LAYER_COUNT
    imul    rax, rcx
    mov     r12, rax
    mov     [rel g_kvq_bytes], r12
    ALLOC_ZERO r12, g_d_kq_caches
    ALLOC_ZERO r12, g_d_vq_caches

    mov     eax, [rel g_cfg_max_seq]
    mov     ecx, [rel g_cfg_nkvh]
    imul    rax, rcx
    mov     ecx, [rel g_cfg_head_dim]
    shr     ecx, 5
    shl     ecx, 1              ; * 2 bytes per FP16 scale
    imul    rax, rcx
    mov     [rel g_kvs_layer_stride], rax
    KV_LAYER_COUNT
    imul    rax, rcx
    mov     r12, rax
    mov     [rel g_kvs_bytes], r12
    ALLOC_ZERO r12, g_d_ks_caches
    ALLOC_ZERO r12, g_d_vs_caches

    ; QSA Sparse Indexer scratch & FP16 compressed key caches
    cmp     dword [rel g_cfg_idx_hd], 0
    je      .skip_idx_alloc
    mov     eax, [rel g_cfg_idx_nh]
    add     eax, [rel g_cfg_idx_kvh]
    imul    eax, [rel g_cfg_idx_hd]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_idx_qk

    mov     eax, [rel g_cfg_idx_nh]
    imul    eax, [rel g_cfg_idx_hd]
    shl     rax, 2
    ALLOC_ZERO rax, g_d_idx_q

    mov     eax, [rel g_cfg_idx_hd]
    shl     rax, 2
    mov     [rel g_idx_tail_stride], rax
    mov     ecx, [rel g_cfg_n_full_layers]
    imul    rax, rcx
    mov     [rel g_idx_tail_bytes], rax
    ALLOC_RECURRENT rax, g_d_idx_tails

    ; max_groups = (max_seq + 3) >> 2
    mov     r13d, [rel g_cfg_max_seq]
    add     r13d, 3
    shr     r13d, 2             ; r13 = max_groups
    mov     [rel g_idx_max_groups], r13
    mov     eax, [rel g_cfg_idx_hd]
    shl     rax, 1              ; * 2 bytes (FP16)
    imul    rax, r13
    mov     [rel g_idx_k_layer_stride], rax
    KV_LAYER_COUNT
    imul    rax, rcx
    mov     [rel g_idx_k_bytes], rax
    ALLOC_ZERO rax, g_d_idx_k_caches

    mov     rax, r13
    shl     rax, 2              ; max_groups * 4 (FP32 scores)
    ALLOC_ZERO rax, g_d_idx_scores

    mov     eax, [rel g_cfg_idx_gbudget]
    test    eax, eax
    jnz     .alloc_topk
    mov     eax, 4
.alloc_topk:
    shl     rax, 2
    ALLOC_ZERO rax, g_d_idx_topk_groups
.skip_idx_alloc:
    ALLOC_ZERO 16,  g_d_pos
%ifdef ENGINE_WORKER
    ; Keep the device address stable across captured decode graph replays.
    mov     edi, [rel g_cfg_max_seq]
    imul    rdi, 12
    call    cuda_alloc
    mov     [rel g_d_mrope], rax
    mov     edi, [rel g_cfg_max_seq]
    imul    rdi, 12
    call    sys_mmap_anon
    mov     [rel g_host_mrope], rax
%endif

    ; Split-K FlashDecoding scratch for single-token decode (32 * nh * hd * 4)
    mov     eax, [rel g_cfg_nheads]
    imul    eax, [rel g_cfg_head_dim]
    imul    rax, SPLIT_K * 4
    ALLOC_ZERO rax, g_d_gqa_part_o
    mov     eax, [rel g_cfg_nheads]
    imul    rax, SPLIT_K * 8
    ALLOC_ZERO rax, g_d_gqa_part_ml

    call    prefill_scratch_alloc

    ; 6. Create non-blocking stream, init expert cache & capture graphs
    call    cuda_stream_create
    mov     [rel g_stream], rax
%ifdef PREFILL_PAIR
    xor     edi, edi
    call    prefill_pair_reserve
%endif
%ifdef PREFILL_layered
    ; Handoff slots grow with the chunk. Reserve them before the expert
    ; cache takes leftover VRAM, or a 8,192-token chunk cannot split.
    extern ensure_handoff
    call    ensure_handoff
%endif
    mov     rdi, [rel g_model_base]
    call    expert_cache_init
%ifdef MODEL_DUAL_GPU
    extern engine_init_peer
    call    engine_init_peer
%endif
    call    expertCache_arm
    call    engine_capture_graphs

    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.err_model:
    mov     edi, 2
    lea     rsi, [rel err_open_model]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.err_magic:
    mov     edi, 2
    lea     rsi, [rel err_bad_magic]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.err_ple:
    mov     edi, 2
    lea     rsi, [rel err_open_ple]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

; Allocate GPU 0 prefill scratch and pinned host windows for the current
; g_pf_chunk_limit. Does not create streams or the expert cache.
prefill_scratch_alloc:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    ; Size one chunk unit before selecting the number that fit.
    ; Use 128 for host-cached models on tight VRAM to preserve expert cache capacity.
    ; A resize re-enters with device pointers still in the size table.
    ; Clear them so every slot is rewritten as a unit size before summing.
    lea     rsi, [rel pf_scratch_begin]
    lea     rdi, [rel pf_scratch_end]
    xor     eax, eax
.clear_scratch:
    mov     [rsi], rax
    add     rsi, 8
    cmp     rsi, rdi
    jb      .clear_scratch
    mov     ebp, PF_UNIT
    test    dword [rel g_cfg_flags], Q4F_HOST_EXPERTS
    jz      .pf_unit_ready
    call    cuda_free_bytes
    mov     rcx, 1536 * 1024 * 1024
    cmp     rax, rcx
    jb      .pf_unit_small
    cmp     dword [rel g_cfg_max_seq], PF_UNIT
    jae     .pf_unit_ready
.pf_unit_small:
    mov     ebp, 128
.pf_unit_ready:
%macro PF_SIZE 2
    mov     qword [rel %2], %1
%endmacro
    mov     eax, [rel g_cfg_hc_d]
    shl     rax, 2
    imul    rax, rbp
    mov     r12, rax
    PF_SIZE r12, g_d_pf_h
    PF_SIZE r12, g_d_pf_hnorm

    mov     eax, [rel g_cfg_hidden]
    shl     rax, 2
    imul    rax, rbp
    mov     r13, rax
    PF_SIZE r13, g_d_pf_x
    PF_SIZE r13, g_d_pf_y
    PF_SIZE r13, g_d_pf_ple_emb
    PF_SIZE r13, g_d_pf_sh_out

    mov     eax, [rel g_cfg_hc_lr]
    shl     rax, 2
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_hc_lr
    mov     eax, [rel g_cfg_hc]
    shl     rax, 2
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_hc_inj

    ; Max K across Q4_0 batched GEMMs: max(hc_d, nheads*head_dim, linvh*linhd)
    mov     eax, [rel g_cfg_nheads]
    imul    eax, [rel g_cfg_head_dim]
    mov     r14d, eax           ; r14 = q_dim
    mov     ecx, [rel g_cfg_linvh]
    imul    ecx, [rel g_cfg_linhd]
    mov     r15d, ecx           ; r15 = v_dim
    cmp     eax, ecx
    cmovb   eax, ecx
    cmp     eax, [rel g_cfg_hc_d]
    cmovb   eax, [rel g_cfg_hc_d]
    imul    rax, rbp            ; max_K * unit bytes (int8 q8_0)
    mov     rbx, rax
    PF_SIZE rbx, g_d_pf_xq
    shr     rbx, 5
    shl     rbx, 3              ; (max_K / 32) * unit * 8 bytes
    PF_SIZE rbx, g_d_pf_xmeta

    ; qkv_dim = 2*linkh*linhd + v_dim
    mov     eax, [rel g_cfg_linkh]
    imul    eax, [rel g_cfg_linhd]
    shl     eax, 1
    add     eax, r15d           ; qkv_dim
    shl     rax, 2
    ; QKV also holds the final topk * hidden scatter until all waves finish.
    mov     ecx, [rel g_cfg_hc_d]
    shl     rcx, 2
    cmp     rax, rcx
    cmovb   rax, rcx
    lea     rcx, [r14 * 8]      ; 2*q_dim*4
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     ecx, [rel g_cfg_topk]
    imul    ecx, [rel g_cfg_hidden]
    shl     rcx, 2
    cmp     rax, rcx
    cmovb   rax, rcx
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_qkv

    ; Ensure g_d_pf_qkv_conv fits max(qkv_dim*4, hc_d*4, q_dim*4, (topk*moe_inter/32)*8) * unit
    mov     eax, [rel g_cfg_linkh]
    imul    eax, [rel g_cfg_linhd]
    shl     eax, 1
    add     eax, r15d
    shl     rax, 2
    mov     ecx, [rel g_cfg_hc_d]
    shl     rcx, 2
    cmp     rax, rcx
    cmovb   rax, rcx
    lea     rcx, [r14 * 4]
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     ecx, [rel g_cfg_topk]
    imul    ecx, [rel g_cfg_moe_inter]
    shr     ecx, 2              ; / 32 * 8
    cmp     rax, rcx
    cmovb   rax, rcx
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_qkv_conv

    ; Ensure g_d_pf_z fits max(v_dim*4, q_dim*4, hidden*4, topk*moe_inter) * unit
    mov     eax, r15d
    cmp     eax, r14d
    cmovb   eax, r14d
    shl     rax, 2
    mov     ecx, [rel g_cfg_hidden]
    shl     rcx, 2
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     ecx, [rel g_cfg_topk]
    imul    ecx, [rel g_cfg_moe_inter]
    cmp     rax, rcx
    cmovb   rax, rcx
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_z

    mov     edi, r15d
    mov     esi, r14d
    call    prefill_attention_width
    shl     rax, 2
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_attn_out

    mov     eax, [rel g_cfg_nkvh]
    imul    eax, [rel g_cfg_head_dim]
    shl     rax, 2
    imul    rax, rbp
    mov     rbx, rax
    PF_SIZE rbx, g_d_pf_k
    PF_SIZE rbx, g_d_pf_v

    mov     eax, [rel g_cfg_linvh]
    shl     rax, 2
    imul    rax, rbp
    mov     rbx, rax
    PF_SIZE rbx, g_d_pf_a
    PF_SIZE rbx, g_d_pf_b

    mov     eax, [rel g_cfg_nexp]
    shl     rax, 2
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_router

    mov     eax, [rel g_cfg_topk]
    shl     rax, 2
    imul    rax, rbp
    mov     rbx, rax
    PF_SIZE rbx, g_d_pf_exp_ids
    PF_SIZE rbx, g_d_pf_exp_w
    PF_SIZE rbx, g_d_pf_moe_tok_idx
    PF_SIZE rbx, g_d_pf_moe_sorted_w

    mov     eax, [rel g_cfg_nexp]
    inc     eax
    ; One header, one partial tile per expert and all complete tiles.
    mov     ecx, [rel g_cfg_topk]
    mov     esi, ebp
    shr     esi, 5
    imul    ecx, esi
    add     eax, ecx
    shl     rax, 4
    add     rax, 4095
    and     rax, -4096
    PF_SIZE rax, g_d_pf_moe_tasks

    mov     eax, [rel g_cfg_sh_inter]
    shl     rax, 2
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_sh_act
    lea     rax, [rbp * 4]
    PF_SIZE rax, g_d_pf_sh_glogit

    cmp     dword [rel g_cfg_idx_hd], 0
    je      .skip_pf_idx_alloc
    mov     eax, [rel g_cfg_idx_nh]
    add     eax, [rel g_cfg_idx_kvh]
    imul    eax, [rel g_cfg_idx_hd]
    shl     rax, 2
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_idx_qk
    mov     eax, [rel g_cfg_idx_nh]
    imul    eax, [rel g_cfg_idx_hd]
    shl     rax, 2
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_idx_q
    mov     rax, [rel g_idx_max_groups]
    imul    rax, QSA_SUB_B * 4
    PF_SIZE rax, g_d_pf_idx_scores
    mov     eax, [rel g_cfg_idx_gbudget]
    test    eax, eax
    jnz     .alloc_pf_topk
    mov     eax, 4
.alloc_pf_topk:
    shl     rax, 2
    imul    rax, rbp
    PF_SIZE rax, g_d_pf_idx_topk
.skip_pf_idx_alloc:
    lea     rsi, [rel pf_scratch_begin]
    lea     rdi, [rel pf_scratch_end]
    xor     ebx, ebx
.sum_scratch:
    add     rbx, [rsi]
    add     rsi, 8
    cmp     rsi, rdi
    jb      .sum_scratch

    ; Amortize host expert transfers across a full batch on dual GPUs.
    call    cuda_free_bytes
    mov     r14d, 1
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_dual_gpu], 0
    jne     .size_batch
%endif
    test    dword [rel g_cfg_flags], Q4F_HOST_EXPERTS
    jnz     .capacity_ready
.size_batch:
    cmp     byte [rel pf_reference], 0
    jne     .capacity_ready
    mov     r15, rax
    sub     rax, 512 * 1024 * 1024
    jbe     .capacity_ready
    xor     edx, edx
    div     rbx
    mov     [rsp + 16], rax
    extern  g_expert_cache_budget_mb
    mov     rcx, [rel g_expert_cache_budget_mb]
    test    rcx, rcx
    jnz     .cache_mb
    ; No fixed budget: grow the scratch up to the requested chunk, then
    ; leave the rest of the card for experts. A 4,096-token prompt keeps
    ; the 4,096 scratch so the expert cache stays large. A longer prompt
    ; may raise the chunk to PF_MAX_B when VRAM remains.
    mov     eax, [rel g_pf_chunk_limit]
    test    eax, eax
    jnz     .chunk_limit_ready
    mov     eax, 4096
.chunk_limit_ready:
    cmp     eax, PF_MAX_B
    jbe     .chunk_limit_capped
    mov     eax, PF_MAX_B
.chunk_limit_capped:
    xor     edx, edx
    div     ebp
    mov     r11, rax
    mov     rax, r15
    sub     rax, 512 * 1024 * 1024
    jbe     .capacity_ready
    xor     edx, edx
    div     rbx
    cmp     rax, r11
    cmova   rax, r11
    mov     r15d, [rel g_pf_chunk_limit]
    test    r15d, r15d
    jnz     .chunk_cap_ready
    mov     r15d, 4096
.chunk_cap_ready:
    cmp     r15d, PF_MAX_B
    jbe     .try_larger
    mov     r15d, PF_MAX_B
    jmp     .try_larger
.cache_mb:
    shl     rcx, 20
    mov     rax, r15
    sub     rax, 512 * 1024 * 1024
    sub     rax, rcx
    jbe     .legacy_batch
    xor     edx, edx
    div     rbx
    mov     rcx, [rsp + 16]
    cmp     rax, rcx
    cmova   rax, rcx
    mov     r11, rax
    mov     eax, 4096
    xor     edx, edx
    div     ebp
    cmp     r11, rax
    jb      .legacy_batch
    mov     rax, r11
    mov     r15d, PF_MAX_B
    jmp     .try_larger
.legacy_batch:
    mov     rax, [rsp + 16]
    mov     r15d, 4096
.try_larger:
    cmp     r14, rax
    jae     .capacity_ready
    lea     ecx, [r14 + 1]
    imul    ecx, ebp
    cmp     ecx, r15d
    ja      .capacity_ready
    cmp     ecx, [rel g_cfg_max_seq]
    ja      .capacity_ready
    imul    ecx, [rel g_cfg_topk]
    cmp     ecx, QUANT_BM_MAX_ROWS
    ja      .capacity_ready
    inc     r14d
    jmp     .try_larger
.capacity_ready:
    mov     rax, r14
    imul    rax, rbp
    mov     [rel g_pf_capacity], rax
    imul    rbx, r14
%ifdef MODEL_DUAL_GPU
    mov     [rel pf_alloc_bytes], rbx
%endif
    mov     rdi, rbx
    call    cuda_alloc
    mov     r15, rax
    mov     rdi, rax
    mov     rsi, rbx
    ZERO_STATE
    lea     rsi, [rel pf_scratch_begin]
    lea     rdi, [rel pf_scratch_end]
.bind_scratch:
    mov     rax, [rsi]
    test    rax, rax
    jz      .next_scratch
    imul    rax, r14
    mov     [rsi], r15
    add     r15, rax
.next_scratch:
    add     rsi, 8
    cmp     rsi, rdi
    jb      .bind_scratch

    imul    r12, r14
    imul    r13, r14
    mov     [rel g_host_pf_h_bytes], r12
    mov     [rel g_host_pf_ple_bytes], r13
    mov     rdi, r12
    call    sys_mmap_anon
    mov     [rel g_host_pf_h], rax
    mov     rdi, rax
    mov     rsi, r12
    call    cuda_host_register
    mov     rdi, r13
    call    sys_mmap_anon
    mov     [rel g_host_pf_ple], rax
    mov     rdi, rax
    mov     rsi, r13
    call    cuda_host_register

    call    prefill_bind_aliases
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void engine_fit_prefill_chunk(uint32 prompt_tokens)
; Resize the live worker scratch so a short prompt keeps the large expert
; cache and a long prompt can use the prompt-sized chunk.
global engine_fit_prefill_chunk
engine_fit_prefill_chunk:
    push    rbx
    mov     ebx, edi
    call    prefill_chunk_limit_for
    mov     ebx, eax
    mov     rdx, [rel g_pf_chunk_limit]
    test    edx, edx
    jnz     .have_limit
    mov     edx, 4096
.have_limit:
    cmp     ebx, edx
    je      .print
    mov     [rel g_pf_chunk_limit], rbx
%ifdef MODEL_DUAL_GPU
    ; Two-card prefill can leave GPU 1's pointers installed. Resize must
    ; free and rebuild from GPU 0, or the pair buffer is allocated on the
    ; wrong card and the CUDA driver faults.
    cmp     byte [rel g_dual_gpu], 0
    je      .primary
    cmp     dword [rel pf_installed], 0
    je      .primary
    lea     rdi, [rel g_engine_rt]
    call    switch_device
.primary:
%endif
    call    prefill_runtime_release
    call    prefill_scratch_alloc
    call    prefill_runtime_bind
.print:
    mov     [rel g_pf_chunk_limit], rbx
    mov     edi, 2
    lea     rsi, [rel msg_pf_chunk]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rel g_pf_capacity]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_pf_nl]
    call    write_cstr
    pop     rbx
    ret

prefill_runtime_release:
    push    rbx
    call    cuda_sync
    call    expertCache_save
    call    expertCache_drop_live
    call    expert_cache_release
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_dual_gpu], 0
    je      .after_peer
    lea     rdi, [rel peer_rt]
    call    switch_device
    call    expert_cache_release
%ifdef PREFILL_PAIR
    mov     edi, 1
    call    prefill_pair_release
%endif
    ; Q4 keeps g_d_pf_h on GPU 0. The peer scratch is a separate slab.
    mov     rdi, [rel peer_pf_base]
    test    rdi, rdi
    jz      .peer_freed
    call    cuda_free
    mov     qword [rel peer_pf_base], 0
.peer_freed:
    lea     rdi, [rel g_engine_rt]
    call    switch_device
.after_peer:
%endif
%ifdef PREFILL_PAIR
    xor     edi, edi
    call    prefill_pair_release
%endif
%ifdef PREFILL_layered
    call    release_handoff
%endif
    mov     rdi, [rel g_d_pf_h]
    test    rdi, rdi
    jz      .host
    call    cuda_free
.host:
    mov     rdi, [rel g_host_pf_h]
    call    cuda_host_unregister
    mov     rdi, [rel g_host_pf_h]
    mov     rsi, [rel g_host_pf_h_bytes]
    test    rdi, rdi
    jz      .ple
    call    sys_munmap
.ple:
    mov     rdi, [rel g_host_pf_ple]
    call    cuda_host_unregister
    mov     rdi, [rel g_host_pf_ple]
    mov     rsi, [rel g_host_pf_ple_bytes]
    test    rdi, rdi
    jz      .cleared
    call    sys_munmap
.cleared:
    xor     eax, eax
    mov     [rel g_d_pf_h], rax
    mov     [rel g_host_pf_h], rax
    mov     [rel g_host_pf_ple], rax
    mov     [rel g_expert_cache_slots], rax
    mov     [rel g_expert_cache_bytes], rax
    pop     rbx
    ret

prefill_runtime_bind:
    ; Keep rbx pushed until return so every nested CUDA driver call enters
    ; with the SysV 16-byte stack alignment it expects.
    push    rbx
%ifdef PREFILL_PAIR
    xor     edi, edi
    call    prefill_pair_reserve
%endif
%ifdef PREFILL_layered
    call    ensure_handoff
%endif
    mov     rdi, [rel g_model_base]
    call    expert_cache_init
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_dual_gpu], 0
    je      .graphs
    ; Switch only the CUDA context before rebasing peer_pf. Calling
    ; switch_device first swaps the freed peer pointers into pf_scratch_begin,
    ; causing init_peer_prefill to clobber GPU 0's new pointers.
    lea     rdi, [rel peer_rt]
    call    set_device_context
    call    init_peer_prefill
    call    swap_device
    mov     rdi, [rel g_model_base]
    call    expert_cache_init
    lea     rdi, [rel g_engine_rt]
    call    switch_device
.graphs:
%endif
    call    engine_capture_graphs
    pop     rbx
    ret

%ifdef MODEL_DUAL_GPU
; Rebase scratch and phase aliases onto the same layout in GPU 1 memory.
global init_peer_prefill, swap_peer_prefill
%ifdef MODEL_Q2_GGUF
section .rodata
peer_copy_op: db "CUDA peer copy (GPU 0 -> GPU 1)", 0
section .text
%endif
init_peer_prefill:
    push    rbx
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel peer_bytes], 0
    je      .scratch
    mov     rdi, [rel peer_bytes]
    call    cuda_alloc
    mov     rdi, rax
    sub     rax, [rel peer_begin]
    mov     [rel peer_slab], rax
    mov     rsi, [rel g_model_base]
    add     rsi, [rsi + Q4H_OFF_GPU_SLAB]
    add     rsi, [rel peer_begin]
    mov     rdx, [rel peer_bytes]
    call    cuda_htod
    ; Q4 keeps KV and recurrent state on GPU 0. Only the Q2 resident path
    ; splits those buffers. Splitting them on Q4 once changed the token.
    ; During decode, recurrent_mirror.c lends GPU 1 an exact local copy.
    cmp     qword [rel g_q2_path], 0
    je      .q4_decode
    ; Bias peer pointers so kernels retain their global layer ordinals.
%macro PEER_KV 2
    imul    rbx, [rel %2], 6
    mov     rdi, rbx
    call    cuda_alloc
    mov     rdi, rax
    sub     rax, rbx
    mov     [rel peer_kv + %1 * 8], rax
    mov     rsi, rbx
    call    cuda_memset_zero
%endmacro
    PEER_KV 0, g_kvq_layer_stride
    PEER_KV 1, g_kvs_layer_stride
    PEER_KV 2, g_kvq_layer_stride
    PEER_KV 3, g_kvs_layer_stride
    PEER_KV 4, g_idx_k_layer_stride
    ; Keep the peer's 18 DeltaNet layers local, with global layer indexing.
    imul    rdi, [rel g_lin_ssm_stride], 18
    mov     [rel peer_ssm_bytes], rdi
    call    cuda_alloc
    mov     rdi, rax
    mov     rsi, [rel peer_ssm_bytes]
    sub     rax, rsi
    mov     [rel peer_ssm], rax
    call    cuda_memset_zero
    lea     rbx, [rel peer_decode]
    jmp     .decode_buffer
.q4_decode:
    ; Prefill can resize between requests. Decode buffers live for the
    ; entire context; after allocation the size table holds device pointers.
    cmp     byte [rel q4_decode_ready], 0
    jne     .scratch
    lea     rbx, [rel peer_decode + g_d_hnorm - g_d_h]
.decode_buffer:
    mov     rdi, [rbx]
    test    rdi, rdi
    jz      .next_buffer
    call    cuda_alloc
    mov     rsi, [rbx]
    mov     [rbx], rax
    mov     rdi, rax
    call    cuda_memset_zero
.next_buffer:
    add     rbx, 8
    lea     rax, [rel peer_decode + g_d_ple_emb - g_d_h]
    cmp     rbx, rax
    jb      .decode_buffer
    mov     byte [rel q4_decode_ready], 1
.scratch:
%endif
    mov     rdi, [rel pf_alloc_bytes]
    call    cuda_alloc
    mov     [rel peer_pf_base], rax
    mov     rbx, rax
    mov     rdi, rax
    mov     rsi, [rel pf_alloc_bytes]
    call    cuda_memset_zero
    call    cuda_sync
    sub     rbx, [rel g_d_pf_h]
    lea     rsi, [rel pf_scratch_begin]
    lea     rdi, [rel peer_pf]
    xor     ecx, ecx
.rebase:
    mov     rax, [rsi + rcx]
    test    rax, rax
    jz      .store
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel peer_slab], 0
    jne     .local
%endif
    cmp     ecx, g_d_pf_h - pf_scratch_begin
    je      .store
.local:
    cmp     ecx, g_d_pf_ple_emb - pf_scratch_begin
    je      .store
    add     rax, rbx
.store:
    mov     [rdi + rcx], rax
    add     ecx, 8
    cmp     ecx, pf_alias_end - pf_scratch_begin
    jb      .rebase
%ifdef PREFILL_layered
    mov     edi, 1
    call    prefill_pair_reserve
%endif
    pop     rbx
    ret
swap_peer_prefill:
%ifdef MODEL_Q2_GGUF
    mov     rax, [rel peer_slab]
    test    rax, rax
    jz      .scratch
    mov     rdx, [rel g_d_slab]
    mov     [rel g_d_slab], rax
    mov     [rel peer_slab], rdx
    cmp     qword [rel g_q2_path], 0
    jne     .resident
    sub     rsp, 8
    call    swap_q4_decode_scratch
    add     rsp, 8
    jmp     .scratch
.resident:
    SWAP_DEVICE_BLOCK g_d_kq_caches, g_lin_cstate_stride, peer_kv
    SWAP_DEVICE_BLOCK g_d_h, g_d_ple_emb, peer_decode
    SWAP_DEVICE_BLOCK g_d_lin_ssm, g_d_lin_ssm + 8, peer_ssm
    mov     rax, [rel g_d_idx_k_caches]
    mov     rdx, [rel peer_kv + 32]
    mov     [rel g_d_idx_k_caches], rdx
    mov     [rel peer_kv + 32], rax
.scratch:
%endif
    SWAP_DEVICE_BLOCK pf_scratch_begin, pf_alias_end, peer_pf
    ret
%ifdef MODEL_Q2_GGUF
section .bss
q4_decode_ready: resb 1
section .text.q4_decode_scratch progbits alloc exec nowrite
global swap_q4_decode_scratch
swap_q4_decode_scratch:
    ; Only intermediate vectors belong to the executing GPU. The residual
    ; crosses the layer boundary in-place, with no second copy of model state.
    SWAP_DEVICE_BLOCK g_d_hnorm, g_d_ple_emb, peer_decode + g_d_hnorm - g_d_h
    ret
section .text
global peer_prefill_input
peer_prefill_input:
    sub     rsp, 8
    mov     rdi, [rel g_d_pf_h]
    mov     rsi, [rel peer_pf + g_d_pf_h - pf_scratch_begin]
    mov     edx, [rel g_pf_B]
    imul    edx, [rel g_cfg_hc_d]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuMemcpyDtoDAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel peer_copy_op]
    call    cuda_check_or_die
    mov     rdi, [rel g_stream]
    add     rsp, 8
    jmp     cuda_stream_sync
%endif
%endif

section .text.prefill_layout progbits alloc exec nowrite
global prefill_attention_width, prefill_bind_aliases
; void prefill_quant_grid(uint32 rows, uint32 *grid_y, uint32 *grid_z)
; Grid Y stays within the CUDA 65,535 limit; extra rows spill into Z.
global prefill_quant_grid
prefill_quant_grid:
    mov     eax, edi
    mov     ecx, 1
    cmp     edi, 65535
    jbe     .quant_grid_store
    mov     eax, edi
    add     eax, 65534
    push    rdx
    xor     edx, edx
    mov     r8d, 65535
    div     r8d
    pop     rdx
    mov     ecx, eax
    mov     eax, 65535
.quant_grid_store:
    test    rsi, rsi
    jz      .quant_grid_z
    mov     [rsi], eax
.quant_grid_z:
    test    rdx, rdx
    jz      .quant_grid_done
    mov     [rdx], ecx
.quant_grid_done:
    ret

; Return the largest FP32 row sharing attention scratch (edi=v_dim, esi=q_dim).
prefill_attention_width:
    mov     eax, edi
    cmp     eax, esi
    cmovb   eax, esi
    mov     ecx, [rel g_cfg_sh_inter]
    shl     rcx, 1
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     ecx, [rel g_cfg_topk]
    mov     edx, [rel g_cfg_moe_inter]
    imul    rcx, rdx
    cmp     rax, rcx
    cmovb   rax, rcx
    ret

; Bind before the peer copies and rebases the complete scratch pointer table.
prefill_bind_aliases:
    mov     rax, [rel g_d_pf_qkv]
    mov     [rel g_d_pf_hc_up], rax
    mov     [rel g_d_pf_ple_qn], rax
    mov     [rel g_d_pf_qg], rax
    mov     [rel g_d_pf_ple_k], rax
    mov     [rel g_d_pf_ple_gnorm], rax

    mov     rax, [rel g_d_pf_z]
    mov     [rel g_d_pf_q], rax
    mov     [rel g_d_pf_moe_xq], rax
    mov     [rel g_d_pf_ple_v], rax

    mov     rax, [rel g_d_pf_qkv_conv]
    mov     [rel g_d_pf_gate], rax
    mov     [rel g_d_pf_moe_xmeta], rax
    mov     [rel g_d_pf_ple_kn], rax
    mov     [rel g_d_pf_ple_cout], rax

    ; Sorted gate rows from later waves must not overwrite earlier results
    ; in QKV, which are scattered by token and rank. Attention is done here
    ; and the shared projection starts only after the expert sum.
    mov     rax, [rel g_d_pf_attn_out]
    mov     [rel g_d_pf_moe_act], rax
    mov     [rel g_d_pf_sh_gu], rax
    mov     rax, [rel g_d_pf_hnorm]
    mov     [rel g_d_pf_ple_gated], rax
    ret

; ----------------------------------------------------------------------------
; void prefill_zero_recurrent(void)
; Zeros DeltaNet, PLE, and attention memory on GPU 0 so a second prefill
; asks for the same experts as the first. Expert slots are left resident.
; Q4 keeps this state on GPU 0. Leaving the attention memory in place makes
; the repeated prompt route elsewhere and count those loads as cache misses.
; ----------------------------------------------------------------------------
section .text.prefill_reset progbits alloc exec nowrite
global prefill_zero_recurrent
prefill_zero_recurrent:
    push    rbx
    RESET_PLE_HISTORY
    mov     eax, [rel g_cfg_n_lin_layers]
    imul    rax, [rel g_lin_ssm_stride]
    mov     rdi, [rel g_d_lin_ssm]
    mov     rsi, rax
    call    .zero_span
    mov     rax, [rel g_lin_cstate_stride]
    mov     ecx, [rel g_cfg_n_lin_layers]
    imul    rax, rcx
    mov     rdi, [rel g_d_lin_cstates]
    mov     rsi, rax
    call    .zero_span
    cmp     qword [rel g_ple_base], 0
    je      .attn
    mov     eax, [rel g_cfg_ple_convk]
    dec     eax
    jle     .attn
    imul    eax, [rel g_cfg_ple_dil]
    mov     ecx, [rel g_cfg_hc_d]
    imul    rax, rcx
    shl     rax, 2
    mov     rdi, [rel g_d_ple_cstate]
    mov     rsi, rax
    call    .zero_span
.attn:
    ; Prefill returns on GPU 0, and Q4 keeps this memory there.
    ; A second pass that keeps it routes to a different expert set.
    mov     rdi, [rel g_d_kq_caches]
    mov     rsi, [rel g_kvq_bytes]
    call    .zero_span
    mov     rdi, [rel g_d_vq_caches]
    mov     rsi, [rel g_kvq_bytes]
    call    .zero_span
    mov     rdi, [rel g_d_ks_caches]
    mov     rsi, [rel g_kvs_bytes]
    call    .zero_span
    mov     rdi, [rel g_d_vs_caches]
    mov     rsi, [rel g_kvs_bytes]
    call    .zero_span
    mov     rdi, [rel g_d_idx_k_caches]
    mov     rsi, [rel g_idx_k_bytes]
    call    .zero_span
    mov     rdi, [rel g_d_idx_tails]
    mov     rsi, [rel g_idx_tail_bytes]
    call    .zero_span
.sync:
    call    cuda_sync
    pop     rbx
    ret
.zero_span:
    test    rdi, rdi
    jz      .zero_skip
    test    rsi, rsi
    jz      .zero_skip
    jmp     cuda_memset_zero
.zero_skip:
    ret

section .text
; ----------------------------------------------------------------------------
section .bss
alignb 8
reset_table:    resq reset_count * 2
%ifdef ENGINE_WORKER
prefix_table:   resq prefix_count * 3
prefix_history: resq 2

section .rodata
prefix_copy_op: db "cuMemcpyDtoDAsync_v2", 0

section .text
extern snapshot_region

%ifdef MODEL_Q2_GGUF
; Preserve the contiguous GPU 0 checkpoint format. Copy only at boundaries,
; not on each recurrent update. edi=1 refreshes GPU 1 after a restore/reset.
sync_peer_ssm:
    cmp     qword [rel peer_ssm_bytes], 0
    je      .done
    push    rdi
    lea     rdi, [rel peer_rt]
    call    switch_device
    mov     rdx, [rel peer_ssm_bytes]
    mov     rsi, [rel g_d_lin_ssm]
    mov     rdi, [rel peer_ssm]
    add     rsi, rdx
    add     rdi, rdx
    cmp     dword [rsp], 0
    je      .copy
    xchg    rsi, rdi
.copy:
    mov     rcx, [rel g_stream]
    call    cuMemcpyDtoDAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel prefix_copy_op]
    call    cuda_check_or_die
    lea     rdi, [rel g_engine_rt]
    call    switch_device
    pop     rdi
.done:
    ret
%endif
%endif

%ifdef ENGINE_WORKER
global engine_prefix
global qwen4_prefix
; edi=0 saves, edi=1 restores. KV and completed index groups are
; append-only. Order recurrent copies with prefill/decode on the same stream.
engine_prefix:
qwen4_prefix:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    xor     r13d, r13d
%ifdef MODEL_Q2_GGUF
    test    edi, edi
    jnz     .restore
    call    sync_peer_ssm
.restore:
%endif
    lea     rsi, [rel g_prev_tok1]
    lea     rdi, [rel prefix_history]
    test    r12d, r12d
    jz      .history
    xchg    rsi, rdi
.history:
    movsq
    movsq
    lea     rbx, [rel prefix_table]
.copy:
    mov     rdx, [rbx+16]
    test    rdx, rdx
    jz      .next
    mov     rsi, [rbx]
    mov     rdi, [rbx+8]
    test    r12d, r12d
    jz      .issue
    xchg    rsi, rdi
.issue:
    mov     rcx, [rel g_stream]
    call    cuMemcpyDtoDAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel prefix_copy_op]
    call    cuda_check_or_die
.next:
    add     rbx, 24
    inc     r13d
    cmp     r13d, prefix_count
    jb      .copy
%ifdef MODEL_Q2_GGUF
    test    r12d, r12d
    jz      .saved
    mov     edi, 1
    call    sync_peer_ssm
.saved:
%endif
    pop     r13
    pop     r12
    pop     rbx
    ret

; Walk live state at an aligned prefill boundary. Only the populated
; portion of each layer belongs to the snapshot, not the capacity stride.
; engine_snapshot(uint32 depth) snapshots [0..depth).
; engine_snapshot_delta(uint32 depth, uint32 base_depth) snapshots fixed
; recurrent state plus the KV slice [base_depth..depth) per full-attn layer.
global engine_snapshot
global qwen4_snapshot
global engine_snapshot_delta
engine_snapshot:
qwen4_snapshot:
    xor     esi, esi
engine_snapshot_delta:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                  ; 6*8 + 8 + 8 = 64 (16B aligned); [rsp] = base_off
    mov     r15d, edi               ; depth
    mov     ebp, esi                ; base_depth
    call    cuda_sync
%ifdef MODEL_Q2_GGUF
    xor     edi, edi
    call    sync_peer_ssm
%endif
    lea     rbx, [rel prefix_table]
.state:
    mov     rdi, [rbx]
    mov     rsi, [rbx+16]
    call    snapshot_region
    add     rbx, 24
    lea     rax, [rel prefix_table + prefix_count * 24]
    cmp     rbx, rax
    jb      .state
%ifdef MODEL_Q2_GGUF
    mov     edi, 1
    call    sync_peer_ssm
%endif
%macro SNAP_LAYERS 2
    mov     rbx, [rel %1]
    mov     r12, [rel %2]
    mov     rax, r12
    imul    rax, rbp
    xor     edx, edx
    mov     ecx, [rel g_cfg_max_seq]
    div     rcx
    mov     [rsp], rax              ; base_off
    mov     rax, r12
    imul    rax, r15
    xor     edx, edx
    mov     ecx, [rel g_cfg_max_seq]
    div     rcx
    sub     rax, [rsp]
    mov     r13, rax                ; delta_len = end_off - base_off
    mov     r14d, [rel g_cfg_n_full_layers]
%%loop:
    test    r14, r14
    jz      %%end
%ifdef MODEL_Q2_GGUF
    extern peer_rt, switch_device
    cmp     qword [rel g_q2_path], 0
    je      %%local
    cmp     r14d, 6
    jne     %%local
    lea     rdi, [rel peer_rt]
    call    switch_device
    imul    rbx, r12, 6
    add     rbx, [rel %1]
%%local:
%endif
    mov     rdi, rbx
    add     rdi, [rsp]
    mov     rsi, r13
    call    snapshot_region
    add     rbx, r12
    dec     r14
    jmp     %%loop
%%end:
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel g_q2_path], 0
    je      %%primary
    lea     rdi, [rel g_engine_rt]
    call    switch_device
%%primary:
%endif
%endmacro
    SNAP_LAYERS g_d_kq_caches, g_kvq_layer_stride
    SNAP_LAYERS g_d_vq_caches, g_kvq_layer_stride
    SNAP_LAYERS g_d_ks_caches, g_kvs_layer_stride
    SNAP_LAYERS g_d_vs_caches, g_kvs_layer_stride
    SNAP_LAYERS g_d_idx_k_caches, g_idx_k_layer_stride
    call    cuda_sync
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; uint32 engine_snapshot_layout(uint32 depth, uint32 base_depth, void *out)
; Serializes the self-describing wire layout for engine_snapshot_delta:
;   u64 recurrent_bytes
;   u32 n_kv_slices (5 * g_cfg_n_full_layers)
;   u64 slice_len[n_kv_slices]
;   u64 tail_bytes (16)
; Returns total header bytes written in eax.
global engine_snapshot_layout
engine_snapshot_layout:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15d, edi               ; depth
    mov     r14d, esi               ; base_depth
    mov     rbx, rdx                ; out cursor
    mov     r12, rdx                ; out start

    ; Sum fixed recurrent state sizes from prefix_table.
    xor     rax, rax
    lea     rcx, [rel prefix_table]
    lea     r8, [rel prefix_table + prefix_count * 24]
.sum_rec:
    add     rax, [rcx + 16]
    add     rcx, 24
    cmp     rcx, r8
    jb      .sum_rec
    mov     [rbx], rax
    add     rbx, 8

    mov     eax, [rel g_cfg_n_full_layers]
    imul    eax, 5
    mov     [rbx], eax
    add     rbx, 4

%macro LAYOUT_SLICE 1
    mov     r13, [rel %1]
    mov     rax, r13
    imul    rax, r14
    xor     edx, edx
    mov     ecx, [rel g_cfg_max_seq]
    div     rcx
    mov     r9, rax                 ; base_off
    mov     rax, r13
    imul    rax, r15
    xor     edx, edx
    mov     ecx, [rel g_cfg_max_seq]
    div     rcx
    sub     rax, r9                 ; delta_len
    mov     ecx, [rel g_cfg_n_full_layers]
%%emit:
    test    ecx, ecx
    jz      %%done
    mov     [rbx], rax
    add     rbx, 8
    dec     ecx
    jmp     %%emit
%%done:
%endmacro
    LAYOUT_SLICE g_kvq_layer_stride
    LAYOUT_SLICE g_kvq_layer_stride
    LAYOUT_SLICE g_kvs_layer_stride
    LAYOUT_SLICE g_kvs_layer_stride
    LAYOUT_SLICE g_idx_k_layer_stride

    mov     qword [rbx], 16         ; tail_bytes (g_prev_tok1 + g_prev_tok2)
    add     rbx, 8
    mov     rax, rbx
    sub     rax, r12
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%endif ; ENGINE_WORKER
section .text
global engine_reset
global qwen4_reset
engine_reset:
qwen4_reset:
    push    rbx
    RESET_PLE_HISTORY
    ; Cancelled prefill may still be queued. Reset in stream order, leaving
    ; the model and captured graphs intact. Optional allocations can be absent.
    lea     rbx, [rel reset_table]
.clear:
    mov     rdi, [rbx]
    mov     rsi, [rbx + 8]
    test    rsi, rsi
    jz      .next
    mov     rdx, [rel g_stream]
    call    cuda_memset_zero_async
.next:
    add     rbx, 16
    lea     rax, [rel reset_table + reset_count * 16]
    cmp     rbx, rax
    jb      .clear
%ifdef ENGINE_WORKER
%ifdef MODEL_Q2_GGUF
    mov     edi, 1
    call    sync_peer_ssm
%endif
%endif
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    pop     rbx
    ret
