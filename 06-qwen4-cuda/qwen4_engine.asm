; ============================================================================
; qwen4_engine.asm — Pure x86-64 NASM Qwen4-35B-A3B CUDA/PTX Inference Engine
;
; Architecture:
;   - Host (NASM): mmaps .asmbin v3 & host-only .ple.bin (0 VRAM for PLE),
;                  does FP16 embed_tokens & 16-head n-gram PLE lookups,
;                  dispatches 19 sm_86 PTX kernels per token via libcuda.so.1.
;   - Device (RTX 3090): holds entire Q4_0 backbone (~19.8 GB), DeltaNet states,
;                        KV-cache, and runs zero-sync layer-by-layer forward pass.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cuda_driver.inc"
%include "qwen4_format.inc"

extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_exit_group
extern write_cstr
extern write_u64

extern cuda_init_device
extern cuda_load_ptx_mod_raw
extern cuda_get_fn_raw
extern cuda_alloc
extern cuda_free
extern cuda_memset_zero
extern cuda_memset_zero_async
extern cuda_host_register
extern cuda_htod
extern cuda_dtoh
extern cuda_htod_async
extern cuda_dtoh_async
extern cuda_launch
extern cuda_sync
extern cuda_stream_create
extern cuda_stream_sync
extern cuda_graph_begin
extern cuda_graph_end_instantiate
extern cuda_graph_launch

extern cuda_free_bytes
PF_UNIT             equ 1024
%include "prefill_profile.inc"
QSA_SUB_B           equ PF_UNIT / 16
SPLIT_K             equ 32

section .rodata

ptx_gemv_mod:
    incbin "kernels/gemv_q4_0.ptx"
    db 0

ptx_qwen4_mod:
    incbin "kernels/rotary.ptx"
    incbin "kernels/qwen4_kernels.ptx"
    db 0

ptx_tc_mod:
    incbin "kernels/gemm_q4_0_tc.ptx"
    db 0

ptx_pf_mod:
    incbin "kernels/rotary.ptx"
    incbin "kernels/qwen4_prefill.ptx"
    db 0

; Kernel entry names
kn_quant_q8:        db "quantize_q8_0", 0
kn_gemv_dp4a:       db "gemv_q4_0_dp4a", 0
kn_rmsnorm:         db "rmsnorm_zero_centered", 0
kn_rmsnorm_gated:   db "rmsnorm_gated_sigmoid", 0
kn_gemv_f32:        db "gemv_f32", 0
kn_hc_silu:         db "hc_silu_scale", 0
kn_hc_mix:          db "hc_mix_streams", 0
kn_hc_inject:       db "hc_inject_streams", 0
kn_conv1d:          db "conv1d_silu_step", 0
kn_deltanet:        db "deltanet_step", 0
kn_moe_router:      db "moe_router_topk", 0
kn_argmax:          db "argmax_f32", 0
kn_rope_kv_q4:      db "rope_qnorm_kv_write_q4", 0
kn_qsa_prep:        db "qsa_indexer_prep", 0
kn_qsa_score:       db "qsa_score_groups", 0
kn_qsa_topk:        db "qsa_topk_groups", 0
kn_gqa_q4:          db "gqa_attention_q4_sparse", 0
kn_moe_gu:          db "gemv_q4_0_moe_gate_up_dp4a", 0
kn_moe_down:        db "gemv_q4_0_moe_down_dp4a", 0
kn_swiglu:          db "swiglu_vec", 0
kn_add_gated:       db "add_gated_vec", 0
kn_ple_gate:        db "ple_gate_step", 0
kn_vec_add:         db "vec_add_f32", 0
kn_hc_down_silu:    db "hc_down_silu_dp4a", 0
kn_hc_up_mix:       db "hc_up_mix_dp4a", 0
kn_deltanet_pf:     db "deltanet_prefill_chunk", 0
kn_gqa_splitk:      db "gqa_q4_sparse_splitk", 0
kn_gqa_reduce:      db "gqa_q4_splitk_reduce", 0

kn_quant_q8_bm:     db "quantize_q8_0_blockmajor", 0
kn_gemm_q4_tc:      db "gemm_q4_0_tc", 0
kn_hc_up_mix_b:       db "hc_up_mix_q4", 0
kn_gemm_q4_narrow:  db "gemm_q4_0_narrow", 0
kn_moe_bucket:      db "moe_bucket_tokens", 0
kn_moe_gu_tc:       db "moe_gate_up_grouped_tc", 0
kn_sum:             db "sum_experts", 0
kn_moe_dn_tc:       db "moe_down_grouped_tc", 0

kn_rmsnorm_b:       db "rmsnorm_zero_centered_batched", 0
kn_rmsnorm_g_b:     db "rmsnorm_gated_sigmoid_batched", 0
kn_gemm_f32_b:      db "gemm_f32_batched", 0
kn_router_quad:     db "router_scores_quad", 0
kn_hc_mix_b:        db "hc_mix_streams_batched", 0
kn_hc_inj_b:        db "hc_inject_streams_batched", 0
kn_swiglu_b:        db "swiglu_vec_batched", 0
kn_ple_gate_b:      db "ple_gate_step_batched", 0
kn_conv1d_b:        db "conv1d_silu_batched", 0
kn_moe_rtr_b:       db "moe_router_topk_batched", 0
kn_rope_kv_b:       db "rope_qnorm_kv_write_q4_batched", 0
kn_qsa_prep_b:      db "qsa_indexer_prep_batched", 0
kn_qsa_score_b:     db "qsa_score_groups_subbatch", 0
kn_qsa_topk_b:      db "qsa_topk_groups_subbatch", 0
kn_gqa_q4_b:        db "gqa_attention_q4_sparse_batched", 0
kn_qsa_prep_q16:    db "qsa_indexer_prep_q_f16", 0
kn_qsa_prep_k:      db "qsa_indexer_prep_k_only", 0
kn_qsa_score_tc:    db "qsa_score_groups_tc", 0
kn_qsa_score_blk:   db "qsa_score_blocks_tc", 0
kn_qsa_topk_blk:    db "qsa_topk_blocks", 0
kn_gqa_flash_tc:    db "gqa_flash_q4_sparse_tc", 0
kn_dn_wy_prep:      db "deltanet_wy_prep", 0
kn_dn_wy_recur:     db "deltanet_wy_recur_tc", 0

err_open_model:     db "[ERR] Failed to open model .asmbin", 10, 0
err_bad_magic:      db "[ERR] Invalid .asmbin v3 magic/version", 10, 0
err_open_ple:       db "[ERR] Failed to open .ple.bin", 10, 0

align 4
f32_one:            dd 1.0
align 16
half_sign:          times 4 dd 0x80000000
half_magnitude:     times 4 dd 0x0fffe000
half_bias:          times 4 dd 0x38000000
half_tiny:          times 4 dd 0x007fffff

section .bss
alignb 16

; --- CUDA Runtime & PTX Kernel Handles ---
global g_q4_rt
global g_ctx
g_q4_rt:            resb CU_RT_SIZE
g_ctx:              resb CTX_SIZE
g_mod_gemv:         resq 1
g_mod_qwen4:        resq 1
g_mod_tc:           resq 1
g_mod_pf:           resq 1

fn_quant_q8:        resq 1
fn_gemv_dp4a:       resq 1
fn_rmsnorm:         resq 1
fn_rmsnorm_gated:   resq 1
fn_gemv_f32:        resq 1
fn_hc_silu:         resq 1
fn_hc_mix:          resq 1
fn_hc_inject:       resq 1
fn_conv1d:          resq 1
fn_deltanet:        resq 1
fn_moe_router:      resq 1
fn_argmax:          resq 1
fn_rope_kv_q4:      resq 1
fn_qsa_prep:        resq 1
fn_qsa_score:       resq 1
fn_qsa_topk:        resq 1
fn_gqa_q4:          resq 1
fn_moe_gu:          resq 1
fn_moe_down:        resq 1
fn_swiglu:          resq 1
fn_add_gated:       resq 1
fn_ple_gate:        resq 1
fn_vec_add:         resq 1
fn_hc_down_silu:    resq 1
fn_hc_up_mix:       resq 1
fn_deltanet_pf:     resq 1
fn_gqa_splitk:      resq 1
fn_gqa_reduce:      resq 1

fn_quant_q8_bm:     resq 1
fn_gemm_q4_tc:      resq 1
fn_hc_up_mix_b:       resq 1
fn_gemm_q4_narrow:  resq 1
fn_moe_bucket:      resq 1
fn_moe_gu_tc:       resq 1
fn_sum:             resq 1
fn_moe_dn_tc:       resq 1

fn_rmsnorm_b:       resq 1
fn_rmsnorm_g_b:     resq 1
fn_gemm_f32_b:      resq 1
fn_router_quad:     resq 1
fn_hc_mix_b:        resq 1
fn_hc_inj_b:        resq 1
fn_swiglu_b:        resq 1
fn_ple_gate_b:      resq 1
fn_conv1d_b:        resq 1
fn_moe_rtr_b:       resq 1
fn_rope_kv_b:       resq 1
fn_qsa_prep_b:      resq 1
fn_qsa_score_b:     resq 1
fn_qsa_topk_b:      resq 1
fn_gqa_q4_b:        resq 1
fn_qsa_prep_q16:    resq 1
fn_qsa_prep_k:      resq 1
fn_qsa_score_tc:    resq 1
fn_qsa_score_blk:   resq 1
fn_qsa_topk_blk:    resq 1
fn_gqa_flash_tc:    resq 1
fn_dn_wy_prep:      resq 1
fn_dn_wy_recur:     resq 1

; --- Host mmap & Model Config ---
g_model_base:       resq 1
g_model_size:       resq 1
g_embed_base:       resq 1
global g_vision_count, g_vision_grids, g_vision_rows
g_vision_count:     resd 1
g_vision_grids:     resd 8 * 3    ; first pad position, merged height, width
alignb 32
g_vision_rows:      resw 16384 * 2048
g_layer_descs:      resq 1
g_ple_base:         resq 1
g_ple_size:         resq 1
g_ple_table:        resq 1

global g_cfg_hidden
global g_cfg_nlayers
global g_cfg_vocab
global g_cfg_eos
global g_cfg_max_seq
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
g_cfg_idx_nh:       resd 1
g_cfg_idx_kvh:      resd 1
g_cfg_idx_hd:       resd 1
g_cfg_idx_budget:   resd 1
g_cfg_idx_comp:     resd 1
g_cfg_idx_gbudget:  resd 1
g_cfg_n_lin_layers: resd 1
g_cfg_n_full_layers: resd 1

; --- GPU Weight Slab & Descriptors ---
g_d_slab:           resq 1
g_slab_bytes:       resq 1
g_off_final_hc:     resq 1
g_off_lm_wq:        resq 1
g_off_lm_ws:        resq 1
g_off_ple_gpu:      resq 1

; --- GPU Scratch & Persistent State Pointers ---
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
g_d_ple_emb:        resq 1
g_d_ple_k:          resq 1
g_d_ple_kn:         resq 1
g_d_ple_qn:         resq 1
g_d_ple_v:          resq 1
g_d_ple_gated:      resq 1
g_d_ple_gnorm:      resq 1
g_d_ple_cout:       resq 1
g_d_ple_cstate:     resq 1
global g_d_logits
g_d_logits:         resq 1
g_d_out_tok:        resq 1
g_d_pos:            resq 1
g_d_mrope:          resq 1
g_host_mrope:       resq 1
g_d_gqa_part_o:     resq 1
g_d_gqa_part_ml:    resq 1

; CUDA stream & captured graphs (decode + prefill)
g_stream:           resq 1
g_graph_decode:     resq 1
g_graph_prefill:    resq 1

; Persistent layer states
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

; QSA Indexer scratch & compressed key cache
g_d_idx_qk:         resq 1
g_d_idx_q:          resq 1
g_d_idx_tails:      resq 1
g_d_idx_k_caches:   resq 1
g_d_idx_scores:     resq 1
g_d_idx_topk_groups: resq 1
g_idx_k_layer_stride: resq 1
g_idx_tail_stride:  resq 1
g_idx_max_groups:   resq 1

; Batched prefill state, host pinned staging & GPU scratch
global g_pf_capacity
g_pf_capacity:      resq 1
g_pf_B:             resd 1
g_pf_start_pos:     resd 1
g_host_pf_h:        resq 1
g_host_pf_ple:      resq 1

; Contiguous size table during init, replaced by device pointers.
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
g_d_pf_router:      resq 1
g_d_pf_exp_ids:     resq 1
g_d_pf_exp_w:       resq 1
g_d_pf_moe_tasks: resq 1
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

; Host scratch buffers (pinned page-aligned DMA block: 11 * 4096 = 45056 B)
alignb 4096
g_host_h:           resd 8192       ; 32768 B
g_host_ple:         resd 2048       ;  8192 B
g_pos_host:         resd 1          ;     4 B
g_out_tok_host:     resd 1          ;     4 B
g_host_dma_pad:     resb 4088       ; pad to 45056 B
g_prev_tok1:        resq 1
g_prev_tok2:        resq 1
g_statbuf:          resb STAT_SIZE

; Reusable kernel launch state
g_lcfg:             resb LAUNCH_CFG_SIZE
g_kargs:            resq 24
g_kptrs:            resq 24

section .text
%ifdef QWEN4_WORKER
%include "vision_positions.inc"
%endif

global qwen4_init
global qwen4_forward_token
global qwen4_prefill_chunk

; ----------------------------------------------------------------------------
; Helper: fp16_to_f32_scalar (edi = uint16 -> xmm0 = float32)
; Handles zero, normal, and subnormal/inf safely.
; ----------------------------------------------------------------------------
fp16_to_f32_scalar:
    mov     eax, edi
    and     eax, 0x7FFF
    jz      .z
    mov     ecx, edi
    and     ecx, 0x8000
    shl     ecx, 16
    mov     edx, eax
    shr     edx, 10
    test    edx, edx
    jz      .z                  ; flush tiny subnormals to 0
    add     edx, 112
    shl     edx, 23
    and     eax, 0x03FF
    shl     eax, 13
    or      eax, edx
    or      eax, ecx
    movd    xmm0, eax
    ret
.z:
    xorps   xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; r11 = source, r9 = destination, esi = count. Match the scalar conversion
; exactly, including its flush of both signs of zero and tiny values to +0.
expand_half_row:
    xor     r10d, r10d
    mov     eax, esi
    and     eax, -4
    jz      .tail
    pxor    xmm3, xmm3
.four:
    movq    xmm0, [r11 + r10*2]
    movdqa  xmm1, xmm3
    punpcklwd xmm1, xmm0
    movdqa  xmm0, xmm1
    pand    xmm1, [rel half_sign]
    psrld   xmm0, 3
    pand    xmm0, [rel half_magnitude]
    movdqa  xmm2, xmm0
    pcmpgtd xmm2, [rel half_tiny]
    paddd   xmm0, [rel half_bias]
    por     xmm0, xmm1
    pand    xmm0, xmm2
    movdqu  [r9 + r10*4], xmm0
    add     r10d, 4
    cmp     r10d, eax
    jb      .four
.tail:
    cmp     r10d, esi
    jae     .done
    movzx   edi, word [r11 + r10*2]
    call    fp16_to_f32_scalar
    movss   [r9 + r10*4], xmm0
    inc     r10d
    jmp     .tail
.done:
    ret

; edi = token ID, rsi = first stream of the output row, edx = absolute position.
stage_embedding:
    mov     r9, rsi
    mov     esi, [rel g_cfg_hidden]
    mov     ecx, [rel g_vision_count]
    test    ecx, ecx
    jz      .text
    lea     r8, [rel g_vision_grids]
    xor     r11d, r11d
.grid:
    mov     eax, edx
    sub     eax, [r8]
    jb      .text
    mov     r10d, [r8+4]
    imul    r10d, [r8+8]
    cmp     eax, r10d
    jb      .image
    add     r11d, r10d
    add     r8, 12
    dec     ecx
    jnz     .grid
.text:
    mov     r11d, edi
    imul    r11, rsi
    mov     rax, [rel g_embed_base]
    jmp     .expand
.image:
    add     r11d, eax
    shl     r11, 11
    lea     rax, [rel g_vision_rows]
.expand:
    lea     r11, [rax + r11*2]
    call    expand_half_row
    mov     ecx, [rel g_cfg_hc_d]
    sub     ecx, esi
    lea     rdi, [r9 + rsi*4]
    mov     rsi, r9
    ; Forward copy repeats the first stream over the remaining streams.
    rep movsd
    ret

; ----------------------------------------------------------------------------
; Helper: init_kptrs(n_args in ecx) — fills g_kptrs[i] = &g_kargs[i]
; ----------------------------------------------------------------------------
init_kptrs:
    lea     rax, [rel g_kargs]
    lea     rdx, [rel g_kptrs]
    xor     r8d, r8d
.lp:
    cmp     r8d, ecx
    jge     .done
    lea     r9, [rax + r8 * 8]
    mov     [rdx + r8 * 8], r9
    inc     r8d
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; Helper: dispatch_kernel(rdi=fn, esi=gx, edx=gy, ecx=bx, r8d=by, r9d=nargs)
; ----------------------------------------------------------------------------
dispatch_kernel:
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    mov     ecx, r9d
    call    init_kptrs
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi

    lea     rax, [rel g_lcfg]
    mov     [rax + LAUNCH_GRID_X], esi
    mov     [rax + LAUNCH_GRID_Y], edx
    mov     dword [rax + LAUNCH_GRID_Z], 1
    mov     [rax + LAUNCH_BLOCK_X], ecx
    mov     [rax + LAUNCH_BLOCK_Y], r8d
    mov     dword [rax + LAUNCH_BLOCK_Z], 1
    mov     dword [rax + LAUNCH_SHARED_BYTES], 0
    lea     r10, [rel g_kptrs]
    mov     [rax + LAUNCH_PARAMS_PTR], r10
    mov     r10, [rel g_stream]
    mov     [rax + LAUNCH_STREAM], r10
    mov     rsi, rax
    jmp     cuda_launch

; ----------------------------------------------------------------------------
; Helper: run_quant_q8(rdi=d_x, rsi=d_xq, rdx=d_xmeta, ecx=nb)
; ----------------------------------------------------------------------------
run_quant_q8:
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     rdi, [rel fn_quant_q8]
    mov     esi, ecx            ; gridX = nb
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 1
    mov     r9d, 3
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_gemv_q4(rdi=wq_off, rsi=ws_off, rdx=d_x, rcx=d_y, r8d=M, r9d=K)
; Quantizes d_x -> g_d_xq/g_d_xmeta, then falls through to run_gemv_q4_preq.
; ----------------------------------------------------------------------------
run_gemv_q4:
    push    rdi
    push    rsi
    push    rcx
    push    r8
    push    r9
    mov     rdi, rdx            ; d_x
    mov     rsi, [rel g_d_xq]
    mov     rdx, [rel g_d_xmeta]
    mov     ecx, r9d
    shr     ecx, 5              ; nb = K / 32
    call    run_quant_q8
    pop     r9
    pop     r8
    pop     rcx
    pop     rsi
    pop     rdi

; ----------------------------------------------------------------------------
; Helper: run_gemv_q4_preq(rdi=wq_off, rsi=ws_off, rcx=d_y, r8d=M, r9d=K)
; Reuses existing g_d_xq/g_d_xmeta without re-quantizing d_x.
; ----------------------------------------------------------------------------
run_gemv_q4_preq:
    mov     rax, [rel g_d_slab]
    lea     r10, [rax + rdi]    ; d_wq
    lea     r11, [rax + rsi]    ; d_ws

    mov     [rel g_kargs + 0], r10
    mov     [rel g_kargs + 8], r11
    mov     rax, [rel g_d_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], rcx
    mov     [rel g_kargs + 40], r8d
    mov     eax, r9d
    shr     eax, 5
    mov     [rel g_kargs + 48], eax

    mov     rdi, [rel fn_gemv_dp4a]
    lea     esi, [r8d + 3]
    shr     esi, 2
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 7
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_gemv_f32(rdi=w_off, rsi=d_x, rdx=d_y, ecx=M, r8d=K)
; ----------------------------------------------------------------------------
run_gemv_f32:
    mov     rax, [rel g_d_slab]
    add     rax, rdi
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     [rel g_kargs + 24], ecx
    mov     [rel g_kargs + 32], r8d

    mov     rdi, [rel fn_gemv_f32]
    lea     esi, [ecx + 3]
    shr     esi, 2
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 5
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_rmsnorm(rdi=d_x, rsi=w_off, rdx=d_out, ecx=n_groups, r8d=dim, r9d=w_shared)
; ----------------------------------------------------------------------------
run_rmsnorm:
    mov     rax, [rel g_d_slab]
    add     rax, rsi
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 16], rdx
    mov     [rel g_kargs + 24], r8d
    mov     [rel g_kargs + 32], r9d
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 40], eax

    mov     rdi, [rel fn_rmsnorm]
    mov     esi, ecx            ; gridX = n_groups
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 6
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_hc_mix(rdi=hc_norm_off, rsi=dn_q, rdx=dn_s, rcx=up_q, r8=up_s, r9=inj_off_or_0)
; Modular non-coop fused Hyper-Connection mixer (hc_down_silu + 4-stream hc_up_mix).
; ----------------------------------------------------------------------------
run_hc_mix:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rsi            ; dn_q
    mov     r13, rdx            ; dn_s
    mov     r14, rcx            ; up_q
    mov     r15, r8             ; up_s
    mov     rbx, r9             ; inj_off (0 for final mixer)

    ; 1. g_d_hnorm = rmsnorm(g_d_h, hc_norm)
    mov     rsi, rdi
    mov     rdi, [rel g_d_h]
    mov     rdx, [rel g_d_hnorm]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm

    ; 2. Quantize g_d_hnorm -> g_d_xq / g_d_xmeta
    mov     rdi, [rel g_d_hnorm]
    mov     rsi, [rel g_d_xq]
    mov     rdx, [rel g_d_xmeta]
    mov     ecx, [rel g_cfg_hc_d]
    shr     ecx, 5
    call    run_quant_q8

    ; 3. Fused down_proj + silu(x / hc) -> g_d_hc_lr
    mov     rax, [rel g_d_slab]
    lea     rcx, [rax + r12]
    lea     rdx, [rax + r13]
    mov     [rel g_kargs + 0], rcx
    mov     [rel g_kargs + 8], rdx
    mov     rax, [rel g_d_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_hc_lr]
    mov     [rel g_kargs + 32], rax
    mov     eax, [rel g_cfg_hc_lr]
    mov     [rel g_kargs + 40], eax
    mov     ecx, [rel g_cfg_hc_d]
    shr     ecx, 5
    mov     [rel g_kargs + 48], ecx
    mov     ecx, [rel g_cfg_inv_hc]
    mov     [rel g_kargs + 56], ecx

    mov     rdi, [rel fn_hc_down_silu]
    lea     esi, [eax + 3]
    shr     esi, 2
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 8
    call    dispatch_kernel

    ; 4. Quantize g_d_hc_lr -> g_d_xq / g_d_xmeta
    mov     rdi, [rel g_d_hc_lr]
    mov     rsi, [rel g_d_xq]
    mov     rdx, [rel g_d_xmeta]
    mov     ecx, [rel g_cfg_hc_lr]
    shr     ecx, 5
    call    run_quant_q8

    ; 5. Fused 4-stream/warp up_proj + sigmoid + hc_mix_streams -> g_d_x
    mov     rax, [rel g_d_slab]
    lea     rcx, [rax + r14]
    lea     rdx, [rax + r15]
    mov     [rel g_kargs + 0], rcx
    mov     [rel g_kargs + 8], rdx
    mov     rax, [rel g_d_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_hnorm]
    mov     [rel g_kargs + 32], rax
    mov     rax, [rel g_d_x]
    mov     [rel g_kargs + 40], rax
    mov     eax, [rel g_cfg_hc]
    mov     [rel g_kargs + 48], eax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 56], eax
    mov     ecx, [rel g_cfg_hc_lr]
    shr     ecx, 5
    mov     [rel g_kargs + 64], ecx

    mov     rdi, [rel fn_hc_up_mix]
    lea     esi, [eax + 3]
    shr     esi, 2
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 9
    call    dispatch_kernel

    ; 6. If inj_off != 0: g_d_hc_inj = gemv_f32(inj_w, g_d_hnorm) [hc, hc_d]
    test    rbx, rbx
    jz      .done
    mov     rdi, rbx
    mov     rsi, [rel g_d_hnorm]
    mov     rdx, [rel g_d_hc_inj]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hc_d]
    call    run_gemv_f32

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Helper: run_hc_inject(void) — g_d_h += 2*sigmoid(g_d_hc_inj/hc) * g_d_y
; ----------------------------------------------------------------------------
run_hc_inject:
    mov     rax, [rel g_d_h]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_y]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_hc_inj]
    mov     [rel g_kargs + 16], rax
    mov     edx, [rel g_cfg_hc]
    mov     [rel g_kargs + 24], edx
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 32], eax

    mov     rdi, [rel fn_hc_inject]
    lea     esi, [eax + 255]
    shr     esi, 8
    ; edx already holds hc
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 5
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_vec_add(rdi=dst, rsi=src, edx=n)
; ----------------------------------------------------------------------------
run_vec_add:
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], edx
    mov     rdi, [rel fn_vec_add]
    lea     esi, [edx + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 3
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_quant_q8_bm(rdi=d_x, rsi=d_xq, rdx=d_xmeta, ecx=B_rows, r8d=nb)
; Convert row-major input to block-major Q8_0 for batched prefill.
; ----------------------------------------------------------------------------
run_quant_q8_bm:
    xor     eax, eax
run_quant_q8_mix:
    mov     [rel g_kargs + 40], eax
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     [rel g_kargs + 24], ecx
    mov     [rel g_kargs + 32], r8d
    mov     rdi, [rel fn_quant_q8_bm]
    lea     esi, [r8 + 3]
    shr     esi, 2
    mov     edx, ecx            ; gridY = B_rows
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 6
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_gemm_q4_tc(rdi=wq_off, rsi=ws_off, rdx=d_x, rcx=d_y, r8d=M, r9d=K)
; Quantizes d_x [B, K] -> g_d_pf_xq/xmeta, then runs Tensor Core Q4xQ8 GEMM.
; Uses g_pf_B as batch size B.
; ----------------------------------------------------------------------------
run_gemm_q4_tc:
    push    rdi
    push    rsi
    push    rcx
    push    r8
    push    r9
    mov     rdi, rdx
    mov     rsi, [rel g_d_pf_xq]
    mov     rdx, [rel g_d_pf_xmeta]
    mov     ecx, [rel g_pf_B]
    mov     r8d, r9d
    shr     r8d, 5              ; nb = K / 32
    call    run_quant_q8_bm
    pop     r9
    pop     r8
    pop     rcx
    pop     rsi
    pop     rdi

; ----------------------------------------------------------------------------
; Helper: run_gemm_q4_tc_preq(rdi=wq_off, rsi=ws_off, rcx=d_y, r8d=M, r9d=K)
; Reuses existing g_d_pf_xq/g_d_pf_xmeta for Tensor Core Q4xQ8 GEMM.
; ----------------------------------------------------------------------------
run_gemm_q4_tc_preq:
    mov     rax, [rel g_d_slab]
    lea     r10, [rax + rdi]
    lea     r11, [rax + rsi]
    mov     [rel g_kargs + 0], r10
    mov     [rel g_kargs + 8], r11
    mov     rax, [rel g_d_pf_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], rcx
    mov     [rel g_kargs + 40], r8d
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 48], edx
    mov     eax, r9d
    shr     eax, 5
    mov     [rel g_kargs + 56], eax

    mov     rdi, [rel fn_gemm_q4_tc]
    lea     esi, [r8d + 63]
    shr     esi, 6              ; (M + 63) / 64
    cmp     r8d, 256
    jne     .wide
    cmp     r9d, 8192
    jne     .wide
    test    edx, 7
    jnz     .wide
    mov     rdi, [rel fn_gemm_q4_narrow]
    shr     edx, 3
    jmp     .launch
.wide:
    add     edx, 31
    shr     edx, 5              ; (B + 31) / 32
.launch:
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 8
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_gemm_f32_b(rdi=w_off, rsi=d_x, rdx=d_y, ecx=M, r8d=K)
; ----------------------------------------------------------------------------
run_gemm_f32_b:
    xor     r10d, r10d
    xor     r11d, r11d
run_gemm_f32_pair_b:
    mov     [rel g_kargs + 48], r10
    mov     [rel g_kargs + 56], r11
    mov     rax, [rel g_d_slab]
    add     rax, rdi
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     [rel g_kargs + 24], ecx
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 32], edx
    mov     [rel g_kargs + 40], r8d

    mov     rdi, [rel fn_gemm_f32_b]
    lea     esi, [ecx + 3]
    shr     esi, 2
    test    r10, r10
    jz      .ordinary
    shr     edx, 2
    jmp     .launch
.ordinary:
    ; Narrow projections need more independent blocks to fill the GPU.
    cmp     ecx, 4
    jbe     .launch
    add     edx, 7
    shr     edx, 3              ; gridY = (B + 7) / 8
.launch:
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 8
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_rmsnorm_b(rdi=d_x, rsi=w_off, rdx=d_out, ecx=ngrp, r8d=dim, r9d=w_shared)
; ----------------------------------------------------------------------------
run_rmsnorm_b:
    xor     r10d, r10d
    xor     r11d, r11d
    jmp     run_rmsnorm_outputs
run_rmsnorm_mix:
    test    r8d, 31
    jnz     run_rmsnorm_b
    mov     r10, [rel g_d_pf_xq]
    mov     r11, [rel g_d_pf_xmeta]
run_rmsnorm_outputs:
    mov     [rel g_kargs + 64], r10
    mov     [rel g_kargs + 72], r11
    mov     rax, [rel g_d_slab]
    add     rax, rsi
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 16], rdx
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 24], edx
    mov     [rel g_kargs + 32], ecx
    mov     [rel g_kargs + 40], r8d
    mov     [rel g_kargs + 48], r9d
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 56], eax

    mov     rdi, [rel fn_rmsnorm_b]
    mov     esi, ecx            ; gridX = ngrp
    ; edx already holds B
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 10
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_hc_mix_b(rdi=hc_norm_off, rsi=dn_q, rdx=dn_s, rcx=up_q, r8=up_s, r9=inj_off_or_0)
; Batched Hyper-Connection mixer over g_d_pf_h -> g_d_pf_x (+ g_d_pf_hc_inj).
; ----------------------------------------------------------------------------
run_hc_mix_b:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15, r8
    mov     rbx, r9

    ; 1. g_d_pf_hnorm = rmsnorm(g_d_pf_h, hc_norm)
    mov     rsi, rdi
    mov     rdi, [rel g_d_pf_h]
    mov     rdx, [rel g_d_pf_hnorm]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm_mix

    mark mix_normalize
    ; 2. g_d_pf_hc_lr = down_proj(g_d_pf_hnorm) [B, hc_lr]
    mov     rdi, r12
    mov     rsi, r13
    mov     rcx, [rel g_d_pf_hc_lr]
    mov     r8d, [rel g_cfg_hc_lr]
    mov     r9d, [rel g_cfg_hc_d]
    test    dword [rel g_cfg_hidden], 31
    jnz     .separate_quant
    call    run_gemm_q4_tc_preq
    jmp     .down_ready
.separate_quant:
    mov     rdx, [rel g_d_pf_hnorm]
    call    run_gemm_q4_tc
.down_ready:

    mark mix_down
    ; 3. Apply SiLU while converting the low-rank output, without a round trip.
    mov     rdi, [rel g_d_pf_hc_lr]
    mov     rsi, [rel g_d_pf_xq]
    mov     rdx, [rel g_d_pf_xmeta]
    mov     ecx, [rel g_pf_B]
    mov     r8d, [rel g_cfg_hc_lr]
    shr     r8d, 5
    mov     eax, [rel g_cfg_inv_hc]
    call    run_quant_q8_mix

    ; Keep all four streams on chip for full tiles of the native model.
    cmp     dword [rel g_cfg_hc_lr], 256
    jne     .split_mix
    cmp     dword [rel g_cfg_hidden], 2048
    jne     .split_mix
    cmp     dword [rel g_cfg_hc], 4
    jne     .split_mix
    mov     edx, [rel g_pf_B]
    test    edx, 31
    jnz     .split_mix
    mov     rax, [rel g_d_slab]
    lea     rcx, [rax + r14]
    mov     [rel g_kargs], rcx
    add     rax, r15
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_pf_x]
    mov     [rel g_kargs + 32], rax
    mov     [rel g_kargs + 40], edx
    mov     rax, [rel g_d_pf_hnorm]
    mov     [rel g_kargs + 48], rax
    mov     rdi, [rel fn_hc_up_mix_b]
    mov     esi, 128
    shr     edx, 5
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 7
    call    dispatch_kernel
    jmp     .mixed
.split_mix:
    ; 4. g_d_pf_hc_up = up_proj(g_d_pf_hc_lr) [B, hc_d]
    mov     rdi, r14
    mov     rsi, r15
    mov     rcx, [rel g_d_pf_hc_up]
    mov     r8d, [rel g_cfg_hc_d]
    mov     r9d, [rel g_cfg_hc_lr]
    call    run_gemm_q4_tc_preq

    mark mix_up_and_scale
    ; 5. hc_mix_streams_batched(hnorm, hc_up, x, B, hc, hidden)
    mov     rax, [rel g_d_pf_hnorm]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_hc_up]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_x]
    mov     [rel g_kargs + 16], rax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 24], edx
    mov     eax, [rel g_cfg_hc]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 40], eax
    mov     rdi, [rel fn_hc_mix_b]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 6
    call    dispatch_kernel

.mixed:
    mark mix_streams
    ; 6. If inj_off != 0: g_d_pf_hc_inj = gemm_f32_batched(inj_w, hnorm)
    test    rbx, rbx
    jz      .done
    mov     rdi, rbx
    mov     rsi, [rel g_d_pf_hnorm]
    mov     rdx, [rel g_d_pf_hc_inj]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hc_d]
    call    run_gemm_f32_b

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Helper: run_hc_inject_b(void)
; ----------------------------------------------------------------------------
run_hc_inject_b:
    xor     eax, eax
run_hc_inject_shared_b:
    mov     [rel g_kargs + 48], rax
    mov     rax, [rel g_d_pf_sh_glogit]
    mov     [rel g_kargs + 56], rax
    mov     rax, [rel g_d_pf_h]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_y]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_hc_inj]
    mov     [rel g_kargs + 16], rax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 24], edx
    mov     eax, [rel g_cfg_hc]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 40], eax
    mov     rdi, [rel fn_hc_inj_b]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 8
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; void qwen4_init(const char *model_path, const char *ple_path, uint32 max_seq)
; ----------------------------------------------------------------------------
qwen4_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32             ; 5*8 + 8 + 32 = 80 (16B aligned)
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
    mov     [rel g_prev_tok1], rax
    mov     [rel g_prev_tok2], rax
    mov     eax, [r14 + Q4H_RMS_EPS]
    mov     [rel g_cfg_rms_eps], eax
    mov     eax, [r14 + Q4H_ROPE_THETA]
    mov     [rel g_cfg_rope_theta], eax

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

    ; 3. Init RTX 3090 GPU 0, pin host DMA staging block & load PTX modules
    lea     rdi, [rel g_q4_rt]
    xor     esi, esi
    call    cuda_init_device

    lea     rdi, [rel g_host_h]
    mov     rsi, 45056
    call    cuda_host_register

    lea     rdi, [rel ptx_gemv_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_gemv], rax
    mov     r15, rax

    mov     rdi, r15
    lea     rsi, [rel kn_quant_q8]
    call    cuda_get_fn_raw
    mov     [rel fn_quant_q8], rax

    mov     rdi, r15
    lea     rsi, [rel kn_gemv_dp4a]
    call    cuda_get_fn_raw
    mov     [rel fn_gemv_dp4a], rax

    lea     rdi, [rel ptx_qwen4_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_qwen4], rax
    mov     r15, rax

%macro LOAD_Q4_FN 2
    mov     rdi, r15
    lea     rsi, [rel %1]
    call    cuda_get_fn_raw
    mov     [rel %2], rax
%endmacro
    LOAD_Q4_FN kn_rmsnorm,       fn_rmsnorm
    LOAD_Q4_FN kn_rmsnorm_gated, fn_rmsnorm_gated
    LOAD_Q4_FN kn_gemv_f32,      fn_gemv_f32
    LOAD_Q4_FN kn_hc_silu,       fn_hc_silu
    LOAD_Q4_FN kn_hc_mix,        fn_hc_mix
    LOAD_Q4_FN kn_hc_inject,     fn_hc_inject
    LOAD_Q4_FN kn_conv1d,        fn_conv1d
    LOAD_Q4_FN kn_deltanet,      fn_deltanet
    LOAD_Q4_FN kn_moe_router,    fn_moe_router
    LOAD_Q4_FN kn_argmax,        fn_argmax
    LOAD_Q4_FN kn_rope_kv_q4,    fn_rope_kv_q4
    LOAD_Q4_FN kn_qsa_prep,      fn_qsa_prep
    LOAD_Q4_FN kn_qsa_score,     fn_qsa_score
    LOAD_Q4_FN kn_qsa_topk,      fn_qsa_topk
    LOAD_Q4_FN kn_gqa_q4,        fn_gqa_q4
    LOAD_Q4_FN kn_moe_gu,        fn_moe_gu
    LOAD_Q4_FN kn_moe_down,      fn_moe_down
    LOAD_Q4_FN kn_swiglu,        fn_swiglu
    LOAD_Q4_FN kn_add_gated,     fn_add_gated
    LOAD_Q4_FN kn_ple_gate,      fn_ple_gate
    LOAD_Q4_FN kn_vec_add,       fn_vec_add
    LOAD_Q4_FN kn_hc_down_silu,  fn_hc_down_silu
    LOAD_Q4_FN kn_hc_up_mix,     fn_hc_up_mix
    LOAD_Q4_FN kn_deltanet_pf,   fn_deltanet_pf
    LOAD_Q4_FN kn_gqa_splitk,    fn_gqa_splitk
    LOAD_Q4_FN kn_gqa_reduce,    fn_gqa_reduce

    lea     rdi, [rel ptx_tc_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_tc], rax
    mov     r15, rax
    LOAD_Q4_FN kn_quant_q8_bm,   fn_quant_q8_bm
    LOAD_Q4_FN kn_gemm_q4_tc,    fn_gemm_q4_tc
    LOAD_Q4_FN kn_hc_up_mix_b,     fn_hc_up_mix_b
    LOAD_Q4_FN kn_gemm_q4_narrow, fn_gemm_q4_narrow
    LOAD_Q4_FN kn_moe_bucket,    fn_moe_bucket
    LOAD_Q4_FN kn_moe_gu_tc,     fn_moe_gu_tc
    LOAD_Q4_FN kn_sum, fn_sum
    LOAD_Q4_FN kn_moe_dn_tc,     fn_moe_dn_tc

    lea     rdi, [rel ptx_pf_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_pf], rax
    mov     r15, rax
    LOAD_Q4_FN kn_rmsnorm_b,     fn_rmsnorm_b
    LOAD_Q4_FN kn_rmsnorm_g_b,   fn_rmsnorm_g_b
    LOAD_Q4_FN kn_gemm_f32_b,    fn_gemm_f32_b
    LOAD_Q4_FN kn_router_quad,   fn_router_quad
    LOAD_Q4_FN kn_hc_mix_b,      fn_hc_mix_b
    LOAD_Q4_FN kn_hc_inj_b,      fn_hc_inj_b
    LOAD_Q4_FN kn_swiglu_b,      fn_swiglu_b
    LOAD_Q4_FN kn_ple_gate_b,    fn_ple_gate_b
    LOAD_Q4_FN kn_conv1d_b,      fn_conv1d_b
    LOAD_Q4_FN kn_moe_rtr_b,     fn_moe_rtr_b
    LOAD_Q4_FN kn_rope_kv_b,     fn_rope_kv_b
    LOAD_Q4_FN kn_qsa_prep_b,    fn_qsa_prep_b
    LOAD_Q4_FN kn_qsa_score_b,   fn_qsa_score_b
    LOAD_Q4_FN kn_qsa_topk_b,    fn_qsa_topk_b
    LOAD_Q4_FN kn_gqa_q4_b,      fn_gqa_q4_b
    LOAD_Q4_FN kn_qsa_prep_q16,  fn_qsa_prep_q16
    LOAD_Q4_FN kn_qsa_prep_k,    fn_qsa_prep_k
    LOAD_Q4_FN kn_qsa_score_tc,  fn_qsa_score_tc
    LOAD_Q4_FN kn_qsa_score_blk, fn_qsa_score_blk
    LOAD_Q4_FN kn_qsa_topk_blk,  fn_qsa_topk_blk
    LOAD_Q4_FN kn_gqa_flash_tc,  fn_gqa_flash_tc
    LOAD_Q4_FN kn_dn_wy_prep,    fn_dn_wy_prep
    LOAD_Q4_FN kn_dn_wy_recur,   fn_dn_wy_recur

    ; 4. Upload GPU weight slab in 512 MiB chunks
    mov     rax, [r14 + Q4H_GPU_SLAB_BYTES]
    mov     [rel g_slab_bytes], rax
    mov     rdi, rax
    call    cuda_alloc
    mov     [rel g_d_slab], rax

    mov     rbx, [r14 + Q4H_OFF_GPU_SLAB]
    add     rbx, r14            ; host src
    mov     r12, rax            ; dev dst
    mov     r13, [rel g_slab_bytes] ; remaining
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
%ifdef QWEN4_WORKER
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
%ifdef QWEN4_WORKER
    mov     [rel reset_table + reset_count * 16], rdi
    mov     [rel reset_table + reset_count * 16 + 8], rsi
    %assign reset_count reset_count + 1
%endif
    call    cuda_memset_zero
%endmacro

%macro ALLOC_ZERO 2
    mov     rdi, %1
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

    ; Max Q8 activation buffer: 16384 bytes (supports K up to 16384)
    ALLOC_ZERO 16384, g_d_xq
    ALLOC_ZERO 4096,  g_d_xmeta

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

    ; Q4_0 KV caches (only for n_full_layers):
    ;   kvq_stride = max_seq * nkvh * (head_dim / 2)
    ;   kvs_stride = max_seq * nkvh * (head_dim / 32) * 2
    mov     eax, [rel g_cfg_max_seq]
    mov     ecx, [rel g_cfg_nkvh]
    imul    rax, rcx
    mov     ecx, [rel g_cfg_head_dim]
    shr     ecx, 1
    imul    rax, rcx
    mov     [rel g_kvq_layer_stride], rax
    mov     ecx, [rel g_cfg_n_full_layers]
    imul    rax, rcx
    mov     r12, rax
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
    mov     ecx, [rel g_cfg_n_full_layers]
    imul    rax, rcx
    mov     r12, rax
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
    mov     ecx, [rel g_cfg_n_full_layers]
    imul    rax, rcx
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
%ifdef QWEN4_WORKER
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

    ; Size one 1024-token unit before selecting the number that fit.
%macro PF_SIZE 2
    mov     qword [rel %2], %1
%endmacro
    mov     eax, [rel g_cfg_hc_d]
    imul    r12, rax, PF_UNIT * 4
    PF_SIZE r12, g_d_pf_h
    PF_SIZE r12, g_d_pf_hnorm

    mov     eax, [rel g_cfg_hidden]
    imul    r13, rax, PF_UNIT * 4
    PF_SIZE r13, g_d_pf_x
    PF_SIZE r13, g_d_pf_y
    PF_SIZE r13, g_d_pf_ple_emb
    PF_SIZE r13, g_d_pf_sh_out

    mov     eax, [rel g_cfg_hc_lr]
    imul    rax, PF_UNIT * 4
    PF_SIZE rax, g_d_pf_hc_lr
    mov     eax, [rel g_cfg_hc]
    imul    rax, PF_UNIT * 4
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
    imul    rax, PF_UNIT       ; max_K * PF_UNIT bytes (int8 q8_0)
    mov     rbx, rax
    PF_SIZE rbx, g_d_pf_xq
    shr     rbx, 5
    shl     rbx, 3              ; (max_K / 32) * PF_UNIT * 8 bytes
    PF_SIZE rbx, g_d_pf_xmeta

    ; qkv_dim = 2*linkh*linhd + v_dim
    mov     eax, [rel g_cfg_linkh]
    imul    eax, [rel g_cfg_linhd]
    shl     eax, 1
    add     eax, r15d           ; qkv_dim
    shl     rax, 2
    ; Ensure g_d_pf_qkv fits max(qkv_dim*4, hc_d*4, 2*q_dim*4, topk*moe_inter*4) * PF_UNIT
    mov     ecx, [rel g_cfg_hc_d]
    shl     rcx, 2
    cmp     rax, rcx
    cmovb   rax, rcx
    lea     rcx, [r14 * 8]      ; 2*q_dim*4
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     ecx, [rel g_cfg_topk]
    imul    ecx, [rel g_cfg_moe_inter]
    shl     rcx, 2
    cmp     rax, rcx
    cmovb   rax, rcx
    ; Expert down reuses QKV after the gate activations have been quantized.
    mov     ecx, [rel g_cfg_topk]
    imul    ecx, [rel g_cfg_hidden]
    shl     rcx, 2
    cmp     rax, rcx
    cmovb   rax, rcx
    imul    rax, PF_UNIT
    PF_SIZE rax, g_d_pf_qkv

    ; Ensure g_d_pf_qkv_conv fits max(qkv_dim*4, hc_d*4, q_dim*4, (topk*moe_inter/32)*8) * PF_UNIT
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
    imul    rax, PF_UNIT
    PF_SIZE rax, g_d_pf_qkv_conv

    ; Ensure g_d_pf_z fits max(v_dim*4, q_dim*4, hidden*4, topk*moe_inter) * PF_UNIT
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
    imul    rax, PF_UNIT
    PF_SIZE rax, g_d_pf_z

    ; Ensure g_d_pf_attn_out fits max(v_dim*4, q_dim*4, 2*sh_inter*4) * PF_UNIT
    mov     eax, r15d
    cmp     eax, r14d
    cmovb   eax, r14d
    shl     rax, 2
    mov     ecx, [rel g_cfg_sh_inter]
    shl     rcx, 3
    cmp     rax, rcx
    cmovb   rax, rcx
    imul    rax, PF_UNIT
    PF_SIZE rax, g_d_pf_attn_out

    mov     eax, [rel g_cfg_nkvh]
    imul    eax, [rel g_cfg_head_dim]
    imul    rax, PF_UNIT * 4
    mov     rbx, rax
    PF_SIZE rbx, g_d_pf_k
    PF_SIZE rbx, g_d_pf_v

    mov     eax, [rel g_cfg_linvh]
    imul    rax, PF_UNIT * 4
    mov     rbx, rax
    PF_SIZE rbx, g_d_pf_a
    PF_SIZE rbx, g_d_pf_b

    mov     eax, [rel g_cfg_nexp]
    imul    rax, PF_UNIT * 4
    PF_SIZE rax, g_d_pf_router

    mov     eax, [rel g_cfg_topk]
    imul    rax, PF_UNIT * 4
    mov     rbx, rax
    PF_SIZE rbx, g_d_pf_exp_ids
    PF_SIZE rbx, g_d_pf_exp_w
    PF_SIZE rbx, g_d_pf_moe_tok_idx
    PF_SIZE rbx, g_d_pf_moe_sorted_w

    mov     eax, [rel g_cfg_nexp]
    inc     eax
    ; One header, one partial tile per expert and all complete tiles.
    mov     ecx, [rel g_cfg_topk]
    imul    ecx, PF_UNIT / 32
    add     eax, ecx
    shl     rax, 4
    add     rax, 4095
    and     rax, -4096
    PF_SIZE rax, g_d_pf_moe_tasks

    mov     eax, [rel g_cfg_sh_inter]
    imul    rax, PF_UNIT * 4
    PF_SIZE rax, g_d_pf_sh_act
    PF_SIZE PF_UNIT * 4, g_d_pf_sh_glogit

    cmp     dword [rel g_cfg_idx_hd], 0
    je      .skip_pf_idx_alloc
    mov     eax, [rel g_cfg_idx_nh]
    add     eax, [rel g_cfg_idx_kvh]
    imul    eax, [rel g_cfg_idx_hd]
    imul    rax, PF_UNIT * 4
    PF_SIZE rax, g_d_pf_idx_qk
    mov     eax, [rel g_cfg_idx_nh]
    imul    eax, [rel g_cfg_idx_hd]
    imul    rax, PF_UNIT * 4
    PF_SIZE rax, g_d_pf_idx_q
    mov     rax, [rel g_idx_max_groups]
    imul    rax, QSA_SUB_B * 4
    PF_SIZE rax, g_d_pf_idx_scores
    mov     eax, [rel g_cfg_idx_gbudget]
    test    eax, eax
    jnz     .alloc_pf_topk
    mov     eax, 4
.alloc_pf_topk:
    imul    rax, PF_UNIT * 4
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

    ; Leave room for graphs and other GPU users. Preserve the original
    ; one-unit minimum and the reference mode's chunk boundaries.
    call    cuda_free_bytes
    mov     r14d, 1
    cmp     byte [rel pf_reference], 0
    jne     .capacity_ready
    sub     rax, 512 * 1024 * 1024
    jbe     .capacity_ready
    xor     edx, edx
    div     rbx
.try_larger:
    cmp     r14, rax
    jae     .capacity_ready
    cmp     r14d, PF_MAX_B / PF_UNIT
    jae     .capacity_ready
    lea     ecx, [r14 + 1]
    imul    ecx, PF_UNIT
    cmp     ecx, [rel g_cfg_max_seq]
    ja      .capacity_ready
    imul    ecx, [rel g_cfg_topk]
    cmp     ecx, 65535          ; quantization grid Y
    ja      .capacity_ready
    inc     r14d
    jmp     .try_larger
.capacity_ready:
    imul    rax, r14, PF_UNIT
    mov     [rel g_pf_capacity], rax
    imul    rbx, r14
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

    ; Bind disjoint phase aliases
    mov     rax, [rel g_d_pf_qkv]
    ; PLE consumes the raw key before normalizing the query. Mixing
    ; finishes before attention or expert processing needs this storage.
    mov     [rel g_d_pf_hc_up], rax
    mov     [rel g_d_pf_ple_qn], rax
    mov     [rel g_d_pf_qg], rax
    mov     [rel g_d_pf_moe_act], rax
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

    mov     rax, [rel g_d_pf_attn_out]
    mov     [rel g_d_pf_sh_gu], rax
    mov     rax, [rel g_d_pf_hnorm]
    mov     [rel g_d_pf_ple_gated], rax

    ; 6. Create non-blocking stream & capture decode + prefill CUDA Graphs!
    call    cuda_stream_create
    mov     [rel g_stream], rax

    mov     rdi, [rel g_stream]
    call    cuda_graph_begin
    mov     edi, 1              ; with_lm_head = 1 (decode graph)
    call    record_qwen4_pass
    mov     rdi, [rel g_stream]
    call    cuda_graph_end_instantiate
    mov     [rel g_graph_decode], rax

    mov     rdi, [rel g_stream]
    call    cuda_graph_begin
    xor     edi, edi            ; with_lm_head = 0 (prefill graph, skips lm_head)
    call    record_qwen4_pass
    mov     rdi, [rel g_stream]
    call    cuda_graph_end_instantiate
    mov     [rel g_graph_prefill], rax

    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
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

; ----------------------------------------------------------------------------
%ifdef QWEN4_WORKER
section .bss
alignb 8
reset_table: resq reset_count * 2
prefix_table: resq prefix_count * 3
prefix_history: resq 2
section .rodata
prefix_copy_op: db "cuMemcpyDtoDAsync_v2",0
section .text
extern cuMemcpyDtoDAsync_v2, cuda_check_or_die
global qwen4_prefix
; edi=0 saves, edi=1 restores. KV and completed index groups are
; append-only. Order recurrent copies with prefill/decode on the same stream.
qwen4_prefix:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    xor     r13d, r13d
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
    pop     r13
    pop     r12
    pop     rbx
    ret

; Walk live state at an aligned prefill boundary. Only the populated
; portion of each layer belongs to the snapshot, not the capacity stride.
global qwen4_snapshot
extern snapshot_region
qwen4_snapshot:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15d, edi
    call    cuda_sync
    lea     rbx, [rel prefix_table]
.state:
    mov     rdi, [rbx]
    mov     rsi, [rbx+16]
    call    snapshot_region
    add     rbx, 24
    lea     rax, [rel prefix_table + prefix_count * 24]
    cmp     rbx, rax
    jb      .state
%macro SNAP_LAYERS 2
    mov     rbx, [rel %1]
    mov     r12, [rel %2]
    mov     rax, r12
    imul    rax, r15
    xor     edx, edx
    mov     ecx, [rel g_cfg_max_seq]
    div     rcx
    mov     r13, rax
    mov     r14d, [rel g_cfg_n_full_layers]
%%loop:
    test    r14, r14
    jz      %%end
    mov     rdi, rbx
    mov     rsi, r13
    call    snapshot_region
    add     rbx, r12
    dec     r14
    jmp     %%loop
%%end:
%endmacro
    SNAP_LAYERS g_d_kq_caches, g_kvq_layer_stride
    SNAP_LAYERS g_d_vq_caches, g_kvq_layer_stride
    SNAP_LAYERS g_d_ks_caches, g_kvs_layer_stride
    SNAP_LAYERS g_d_vs_caches, g_kvs_layer_stride
    SNAP_LAYERS g_d_idx_k_caches, g_idx_k_layer_stride
    call    cuda_sync
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

global g_prev_tok1
global qwen4_reset
qwen4_reset:
    push    rbx
    mov     eax, [rel g_cfg_eos]
    mov     [rel g_prev_tok1], rax
    mov     [rel g_prev_tok2], rax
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
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    pop     rbx
    ret
%endif

; Host helper: host_lookup_ple_into(uint32 token_id, float *dst)
; Computes 16 prime-modulo n-gram hashes and decodes hidden FP16 -> FP32 into dst.
; ----------------------------------------------------------------------------
host_lookup_ple_into:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     [rsp + 16], rsi     ; dst float ptr
    mov     r12, [rel g_ple_base]
    test    r12, r12
    jz      .done

    mov     eax, edi            ; t0 = token_id
    mov     r13, [rel g_prev_tok1] ; t1
    mov     r14, [rel g_prev_tok2] ; t2
    ; Update history for next token
    mov     [rel g_prev_tok2], r13
    mov     [rel g_prev_tok1], rax

    ; mixed2 = (t0 * m0) ^ (t1 * m1)
    mov     rcx, rax
    imul    rcx, [r12 + PLEH_MULTIPLIERS + 0]
    mov     rdx, r13
    imul    rdx, [r12 + PLEH_MULTIPLIERS + 8]
    xor     rcx, rdx
    mov     [rsp + 0], rcx      ; mixed2

    ; mixed3 = mixed2 ^ (t2 * m2)
    mov     rdx, r14
    imul    rdx, [r12 + PLEH_MULTIPLIERS + 16]
    xor     rcx, rdx
    mov     [rsp + 8], rcx      ; mixed3

    mov     r15d, [r12 + PLEH_HEAD_DIM] ; head_dim (128 or 16)
    mov     ebp, [r12 + PLEH_NGRAM_HEADS] ; 16
    mov     ebx, [r12 + PLEH_HEADS_PER_NGRAM] ; 8
    xor     r8d, r8d            ; head_idx = 0

.head_lp:
    cmp     r8d, ebp
    jge     .done

    mov     rax, [rsp + 0]
    cmp     r8d, ebx
    cmovge  rax, [rsp + 8]
    ; unsigned remainder: row_in_head = rax % vocab_sizes[head_idx]
    xor     edx, edx
    div     qword [r12 + PLEH_VOCAB_SIZES + r8 * 8]
    add     rdx, [r12 + PLEH_OFFSETS + r8 * 8] ; global row index

    ; src = g_ple_table + row * head_dim * 2 (use r11; fp16_to_f32_scalar clobbers edx)
    imul    rdx, r15
    shl     rdx, 1
    add     rdx, [rel g_ple_table]
    mov     r11, rdx

    ; dst = [rsp + 16] + head_idx * head_dim * 4
    mov     rax, r8
    imul    rax, r15
    mov     r9, [rsp + 16]
    lea     r9, [r9 + rax * 4]

    mov     esi, r15d
    call    expand_half_row
    inc     r8d
    jmp     .head_lp

.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Host helper: host_lookup_ple(uint32 token_id) -> uploads 8 KB FP32 to g_d_ple_emb
; ----------------------------------------------------------------------------
host_lookup_ple:
    cmp     qword [rel g_ple_base], 0
    je      .ret_empty
    sub     rsp, 8
    lea     rsi, [rel g_host_ple]
    call    host_lookup_ple_into
    mov     rdi, [rel g_d_ple_emb]
    lea     rsi, [rel g_host_ple]
    mov     edx, [rel g_cfg_hidden]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
    add     rsp, 8
.ret_empty:
    ret

; ----------------------------------------------------------------------------
; void record_qwen4_pass(uint32 with_lm_head)
; Records all Qwen4 layers (and optional final_hc + lm_head + argmax) onto g_stream
; for CUDA Graph capture. Zero host/device syncs; reads position from g_d_pos.
; ----------------------------------------------------------------------------
record_qwen4_pass:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     [rsp + 0], edi      ; with_lm_head
    mov     qword [rsp + 8], 0  ; lin_idx
    mov     qword [rsp + 16], 0 ; full_idx

    ; Layer loop: L = 0 .. n_layers - 1
    xor     ebp, ebp            ; L = 0
.layer_lp:
    cmp     ebp, [rel g_cfg_nlayers]
    jge     .final_head

    ; r12 = &layer_descs[L]
    mov     eax, ebp
    imul    rax, LD_SIZE
    add     rax, [rel g_layer_descs]
    mov     r12, rax

    ; --- 3a. PLE Layer (only on ple_layer_idx) ---
    cmp     dword [r12 + LD_HAS_PLE], 0
    je      .do_attn_hc
    cmp     qword [rel g_ple_base], 0
    je      .do_attn_hc

    ; r13 = host pointer to PLE_GPU_DESC inside mmap'd file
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

.do_attn_hc:
    ; --- 3b. Attention Hyper-Connection ---
    mov     rdi, [r12 + LD_AHC_NORM]
    mov     rsi, [r12 + LD_AHC_DOWN_WQ]
    mov     rdx, [r12 + LD_AHC_DOWN_WS]
    mov     rcx, [r12 + LD_AHC_UP_WQ]
    mov     r8,  [r12 + LD_AHC_UP_WS]
    mov     r9,  [r12 + LD_AHC_INJECT]
    call    run_hc_mix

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

    ; Optional QSA Sparse Indexer (reuses pre-quantized g_d_x in g_d_xq/g_d_xmeta!)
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

    ; qsa_indexer_prep(qk, q_ln, k_ln, idx_q, tail, kcache, d_pos, idx_nh, idx_hd, rdim, theta, eps)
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

    ; qsa_score_groups(idx_q, kcache, scores, d_pos, idx_nh, idx_hd, gbudget)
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

    ; qsa_topk_groups(scores, topk_groups, d_pos, gbudget)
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

.skip_qsa_idx:
    ; k_norm on K before RoPE
    mov     rdi, [rel g_d_k]
    mov     rsi, [r12 + LD_ATTN_A6]
    mov     rdx, [rel g_d_k]
    mov     ecx, [rel g_cfg_nkvh]
    mov     r8d, [rel g_cfg_head_dim]
    mov     r9d, 1
    call    run_rmsnorm

    ; rope_qnorm_kv_write_q4: q_norm -> RoPE(Q,K) -> Q4_0 quant & store KV cache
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
    mov     esi, [rel g_cfg_nkvh]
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
    call    run_hc_inject

    ; --- 3d. MLP Hyper-Connection ---
    mov     rdi, [r12 + LD_MHC_NORM]
    mov     rsi, [r12 + LD_MHC_DOWN_WQ]
    mov     rdx, [r12 + LD_MHC_DOWN_WS]
    mov     rcx, [r12 + LD_MHC_UP_WQ]
    mov     r8,  [r12 + LD_MHC_UP_WS]
    mov     r9,  [r12 + LD_MHC_INJECT]
    call    run_hc_mix

    ; --- 3e. Sparse MoE (Router + Top-K + Batched dp4a Experts) ---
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
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 5
    call    dispatch_kernel

    ; Quantize g_d_x once -> g_d_xq/g_d_xmeta
    mov     rdi, [rel g_d_x]
    mov     rsi, [rel g_d_xq]
    mov     rdx, [rel g_d_xmeta]
    mov     ecx, [rel g_cfg_hidden]
    shr     ecx, 5
    call    run_quant_q8

    ; Batched Top-K gate_up + SiLU -> g_d_moe_act
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [r12 + LD_MOE_GATE_UP_WQ]
    add     rcx, [r12 + LD_MOE_GATE_UP_WS]
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     rax, [rel g_d_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_exp_ids]
    mov     [rel g_kargs + 32], rax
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
    mov     edx, [rel g_cfg_topk]
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 8
    call    dispatch_kernel

    ; Quantize all top_k * moe_inter activations in 1 call
    mov     rdi, [rel g_d_moe_act]
    mov     rsi, [rel g_d_moe_xq]
    mov     rdx, [rel g_d_moe_xmeta]
    mov     ecx, [rel g_cfg_topk]
    imul    ecx, [rel g_cfg_moe_inter]
    shr     ecx, 5
    call    run_quant_q8

    ; Batched Top-K down_proj weighted sum -> g_d_y
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [r12 + LD_MOE_DOWN_WQ]
    add     rcx, [r12 + LD_MOE_DOWN_WS]
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rcx
    mov     rax, [rel g_d_moe_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_moe_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_exp_ids]
    mov     [rel g_kargs + 32], rax
    mov     rax, [rel g_d_exp_w]
    mov     [rel g_kargs + 40], rax
    mov     rax, [rel g_d_y]
    mov     [rel g_kargs + 48], rax
    mov     eax, [rel g_cfg_topk]
    mov     [rel g_kargs + 56], eax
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

    inc     ebp
    jmp     .layer_lp

.final_head:
    cmp     dword [rsp + 0], 0
    je      .rec_done

    ; 4. Final hyper_connection_mixer -> g_d_x [hidden]
    mov     rax, [rel g_model_base]
    add     rax, [rax + Q4H_OFF_GPU_SLAB]
    add     rax, [rel g_off_final_hc]
    mov     r13, rax

    mov     rdi, [r13 + FHC_NORM]
    mov     rsi, [r13 + FHC_DOWN_WQ]
    mov     rdx, [r13 + FHC_DOWN_WS]
    mov     rcx, [r13 + FHC_UP_WQ]
    mov     r8,  [r13 + FHC_UP_WS]
    xor     r9d, r9d
    call    run_hc_mix

    ; 5. lm_head [vocab, hidden] -> g_d_logits
    mov     rdi, [rel g_off_lm_wq]
    mov     rsi, [rel g_off_lm_ws]
    mov     rdx, [rel g_d_x]
    mov     rcx, [rel g_d_logits]
    mov     r8d, [rel g_cfg_vocab]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4

    ; 6. argmax_f32 -> g_d_out_tok
    mov     rax, [rel g_d_logits]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_out_tok]
    mov     [rel g_kargs + 8], rax
    mov     eax, [rel g_cfg_vocab]
    mov     [rel g_kargs + 16], eax
    mov     rdi, [rel fn_argmax]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 3
    call    dispatch_kernel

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
; uint32 qwen4_forward_token(uint32 token_id, uint32 pos, uint32 compute_logits)
; Uploads embedding + PLE + pos, then executes the ENTIRE 40-layer Qwen4 pass
; via ONE single cuGraphLaunch!
; ----------------------------------------------------------------------------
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

    ; 1. Host embed_tokens[token_id] (FP16 -> FP32, replicated hc_count times)
    mov     edx, esi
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

    ; 4. Single cuGraphLaunch for ALL layers!
    mov     rdi, [rel g_graph_prefill]
    cmp     dword [rsp + 8], 0
    je      .do_launch
    mov     rdi, [rel g_graph_decode]
.do_launch:
    mov     rsi, [rel g_stream]
    call    cuda_graph_launch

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
    mov     eax, [rel g_out_tok_host]
    jmp     .fwd_ret

.sync_only:
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    xor     eax, eax

.fwd_ret:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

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
; Runs deltanet_prefill_chunk in SMEM-safe sub-chunks of <= 256 tokens.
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

    ; Fast WY-Chunked Tensor Core DeltaNet path when hd == 128 && B >= 32
    cmp     byte [rel pf_reference], 0
    jne     .dn_serial
    ; Aliases W,U,Qd,Kd into dead g_d_pf_qkv and M,gexp into dead g_d_pf_hnorm (zero extra VRAM)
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
    mov     eax, r14d
    imul    rax, [rel g_pf_capacity]
    shl     rax, 2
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
; Runs batched QSA indexer prep + sub-batched (<=16) group scoring & top-k.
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

    ; qsa_topk_groups_subbatch(scores, topk_sub, sub_start, sub_B, gbudget, max_groups)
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
    push    r12
    mov     r12, rdi

    mov     rdi, [r12 + LD_MOE_ROUTER]
    mov     rsi, [rel g_d_pf_x]
    mov     rdx, [rel g_d_pf_router]
    mov     ecx, [rel g_cfg_nexp]
    mov     r8d, [rel g_cfg_hidden]
    cmp     ecx, 256
    jne     .generic_scores
    cmp     r8d, 2048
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
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 5
    call    dispatch_kernel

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
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 9
    call    dispatch_kernel

    mark routing
    ; Quantize g_d_pf_x [B, hidden] once (reused by MoE gate_up and shared expert!)
    mov     rdi, [rel g_d_pf_x]
    mov     rsi, [rel g_d_pf_xq]
    mov     rdx, [rel g_d_pf_xmeta]
    mov     ecx, [rel g_pf_B]
    mov     r8d, [rel g_cfg_hidden]
    shr     r8d, 5
    call    run_quant_q8_bm

    mark expert_conversion
    ; moe_gate_up_grouped_tc -> g_d_pf_moe_act [B*topk, moe_inter]
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [r12 + LD_MOE_GATE_UP_WQ]
    add     rcx, [r12 + LD_MOE_GATE_UP_WS]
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
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [r12 + LD_MOE_DOWN_WQ]
    add     rcx, [r12 + LD_MOE_DOWN_WS]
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
    pop     r12
    ret

; ----------------------------------------------------------------------------
; void qwen4_prefill_chunk(const uint32 *tok_ids, uint32 start_pos, uint32 chunk_len)
; Processes chunk_len (1..PF_MAX_B) prompt tokens in parallel with Tensor Core
; Q4_0 x Q8_0 GEMM, chunked DeltaNet, and Q4_0 GQA + QSA indexing.
; Updates KV caches, DeltaNet SSM/conv states, PLE conv state, and PLE history.
; Queues layer work. qwen4_forward_token computes final logits and waits
; for all preceding chunks on the same stream.
; ----------------------------------------------------------------------------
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
    mov     qword [rsp + 8], 0  ; lin_idx
    mov     qword [rsp + 16], 0 ; full_idx
    cmp     byte [rel pf_profile], 0
    je      .stage_input
    cmp     esi, 49152
    jne     .stage_input
    mov     byte [rel pf_active], 1
    call    sys_clock_ns
    mov     [rel pf_start], rax
.stage_input:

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
    cmp     qword [rel g_ple_base], 0
    je      .next_stage
    mov     eax, [rel g_cfg_hidden]
    imul    rax, rbx
    shl     rax, 2
    add     rax, [rel g_host_pf_ple]
    mov     rsi, rax
    mov     edi, [rsp + 24]
    call    host_lookup_ple_into

.next_stage:
    inc     ebx
    jmp     .stage_lp

.stage_up:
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
    ; Layer work stays queued on the same stream as the next upload and decode.
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    mark upload
    ; 2. Batched 40-layer forward pass
    xor     ebp, ebp            ; L = 0
.layer_lp:
    cmp     ebp, [rel g_cfg_nlayers]
    jge     .finish

    mov     eax, ebp
    imul    rax, LD_SIZE
    add     rax, [rel g_layer_descs]
    mov     r12, rax

    ; Optional PLE layer
    cmp     dword [r12 + LD_HAS_PLE], 0
    je      .do_attn_hc
    cmp     qword [rel g_ple_base], 0
    je      .do_attn_hc
    call    pf_run_ple_layer
    mark ple

.do_attn_hc:
    mov     rdi, [r12 + LD_AHC_NORM]
    mov     rsi, [r12 + LD_AHC_DOWN_WQ]
    mov     rdx, [r12 + LD_AHC_DOWN_WS]
    mov     rcx, [r12 + LD_AHC_UP_WQ]
    mov     r8,  [r12 + LD_AHC_UP_WS]
    mov     r9,  [r12 + LD_AHC_INJECT]
    call    run_hc_mix_b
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

    mov     rdi, r12
    mov     rsi, [rsp + 8]
    mov     edx, r14d
    mov     ecx, r15d
    call    pf_run_deltanet_chunks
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
    test    dword [rel g_cfg_linhd], 31
    cmovz   rax, [rel g_d_pf_xq]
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
    call    run_gemm_q4_tc_preq
    jmp     .linear_projected
.pack_separately:
    call    run_gemm_q4_tc
.linear_projected:
    inc     qword [rsp + 8]     ; lin_idx++
    jmp     .attn_inject

.do_full_attn:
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

    ; gqa_attention_q4_sparse_batched (14 params)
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
    ; Use Q16-block Tensor Core FlashAttention when idx_nh == 4 && idx_hd == 128 && nh%4==0 && grp%4==0 && hd<=256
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
    mov     esi, [rel g_cfg_nkvh]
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
    call    run_hc_inject_b
    mark mix_inject

    mov     rdi, [r12 + LD_MHC_NORM]
    mov     rsi, [r12 + LD_MHC_DOWN_WQ]
    mov     rdx, [r12 + LD_MHC_DOWN_WS]
    mov     rcx, [r12 + LD_MHC_UP_WQ]
    mov     r8,  [r12 + LD_MHC_UP_WS]
    mov     r9,  [r12 + LD_MHC_INJECT]
    call    run_hc_mix_b

    mark mix_weights
    mov     rdi, r12
    call    pf_run_moe_and_shared
    mark shared_and_merge

    inc     ebp
    jmp     .layer_lp

.finish:
    cmp     byte [rel pf_active], 0
    je      .pf_return
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    call    pf_report
.pf_return:

    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
