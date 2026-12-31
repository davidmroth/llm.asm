; ============================================================================
; engine.asm — Pure x86-64 NASM + sm_86 PTX Hybrid MoE Inference Engine Core
;
; Composes modular domain PTX libraries and execution sub-units:
;   - kernels/{gemv_q4_0, gemm_q4_0_tc, hyperconnection, deltanet,
;              rotary + attention, moe}.ptx
;   - engine_dispatch.inc : Kernel launch dispatcher & primitive wrappers
;   - engine_decode.inc   : CUDA Graph capture & single-token decode pass
;   - engine_prefill.inc  : Batched Tensor Core prefill pipelines
;   - prefill.asm         : Public Prefill interface for CLI and worker
;
; Companion modules (linked separately):
;   - cuda_driver.asm     : libcuda.so.1 Driver API bindings
;   - memory_manager.asm  : .asmbin/.ple.bin loader, VRAM/host allocator, state
;   - expert_cache.asm    : MoE routed expert residency & pointer resolution
;   - ple.asm             : Host FP16->FP32, multimodal embedding & PLE lookup
; ============================================================================

bits 64
default rel

%define ENGINE_CORE_OWNER 1
%include "engine_state.inc"
%ifdef EXPERIMENTAL_DECODE_PAIR
%include "expert_dma.inc"
extern peer_bytes
%endif

extern sys_exit_group
extern write_cstr
extern write_u64

extern cuda_load_ptx_mod_raw
extern cuda_get_fn_raw
extern cuda_htod_async
extern cuda_htod
extern cuda_dtoh_async
extern cuda_launch
extern cuda_stream_sync
extern cuda_graph_begin
extern cuda_graph_end_instantiate
extern cuda_graph_launch
extern cuda_note_step
extern cuda_note_layer

%ifdef MOE_ACCOUNT
%include "moe_account.inc"
%endif
%include "decode_timing.inc"
%include "prefill_timing.inc"
%include "prefill_profile.inc"
%include "gpu_math.inc"

section .rodata

ptx_gemv_mod:
    incbin "kernels/gemv_q4_0.ptx"
    db 0

ptx_tc_mod:
    incbin "kernels/gemm_q4_0_tc.ptx"
    db 0

ptx_hc_mod:
    incbin "kernels/hyperconnection.ptx"
    db 0

ptx_deltanet_mod:
    incbin "kernels/deltanet.ptx"
    db 0

ptx_attn_mod:
    incbin "kernels/rotary.ptx"
    incbin "kernels/attention.ptx"
    db 0

ptx_moe_mod:
    incbin "kernels/moe.ptx"
    db 0
%ifdef GPU_MATH
ptx_fast_mod:
    incbin "kernels/rotary.ptx"
    incbin "kernels/decode_fast.ptx"
    db 0
ptx_prefill_mod:
    incbin "kernels/rotary.ptx"
    incbin "kernels/prefill_fast.ptx"
    db 0
%endif
%ifdef MODEL_Q2_GGUF
kn_expand_q2: db "expand_q2_experts", 0
%endif

; --- Kernel entry names ---
; gemv_q4_0.ptx
kn_quant_q8:        db "quantize_q8_0", 0
kn_gemv_dp4a:       db "gemv_q4_0_dp4a", 0

; gemm_q4_0_tc.ptx
kn_quant_q8_bm:     db "quantize_q8_0_blockmajor", 0
kn_quant_q8_wave:   db "quantize_q8_0_wave", 0
kn_gemm_q4_tc:      db "gemm_q4_0_tc", 0
kn_hc_up_mix_b:     db "hc_up_mix_q4", 0
kn_gemm_q4_narrow:  db "gemm_q4_0_narrow", 0
kn_moe_bucket:      db "moe_bucket_tokens", 0
kn_moe_gu_tc:       db "moe_gate_up_grouped_tc", 0
kn_sum:             db "sum_experts", 0
kn_moe_dn_tc:       db "moe_down_grouped_tc", 0

; hyperconnection.ptx
kn_rmsnorm:         db "rmsnorm_zero_centered", 0
kn_gemv_f32:        db "gemv_f32", 0
kn_hc_silu:         db "hc_silu_scale", 0
kn_hc_mix:          db "hc_mix_streams", 0
kn_hc_inject:       db "hc_inject_streams", 0
kn_argmax:          db "argmax_f32", 0
kn_ple_gate:        db "ple_gate_step", 0
kn_vec_add:         db "vec_add_f32", 0
kn_hc_down_silu:    db "hc_down_silu_dp4a", 0
kn_hc_up_mix:       db "hc_up_mix_dp4a", 0
kn_rmsnorm_b:       db "rmsnorm_zero_centered_batched", 0
kn_gemm_f32_b:      db "gemm_f32_batched", 0
kn_hc_mix_b:        db "hc_mix_streams_batched", 0
kn_hc_inj_b:        db "hc_inject_streams_batched", 0
kn_ple_gate_b:      db "ple_gate_step_batched", 0

; deltanet.ptx
kn_rmsnorm_gated:   db "rmsnorm_gated_sigmoid", 0
kn_conv1d:          db "conv1d_silu_step", 0
kn_deltanet:        db "deltanet_step", 0
kn_deltanet_pf:     db "deltanet_prefill_chunk", 0
kn_rmsnorm_g_b:     db "rmsnorm_gated_sigmoid_batched", 0
kn_conv1d_b:        db "conv1d_silu_batched", 0
kn_dn_wy_prep:      db "deltanet_wy_prep", 0
kn_dn_wy_recur:     db "deltanet_wy_recur_tc", 0

; attention.ptx (+ rotary.ptx)
kn_rope_kv_q4:      db "rope_qnorm_kv_write_q4", 0
kn_qsa_prep:        db "qsa_indexer_prep", 0
kn_qsa_score:       db "qsa_score_groups", 0
kn_qsa_topk:        db "qsa_topk_groups", 0
kn_gqa_q4:          db "gqa_attention_q4_sparse", 0
kn_gqa_splitk:      db "gqa_q4_sparse_splitk", 0
kn_gqa_reduce:      db "gqa_q4_splitk_reduce", 0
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

; moe.ptx
kn_moe_router:      db "moe_router_topk", 0
kn_moe_gu:          db "gemv_q4_0_moe_gate_up_dp4a", 0
kn_moe_down:        db "gemv_q4_0_moe_down_dp4a", 0
kn_swiglu:          db "swiglu_vec", 0
kn_add_gated:       db "add_gated_vec", 0
kn_router_quad:     db "router_scores_quad", 0
kn_swiglu_b:        db "swiglu_vec_batched", 0
kn_moe_rtr_b:       db "moe_router_topk_batched", 0

section .bss
alignb 16

g_mod_gemv:         resq 1
g_mod_tc:           resq 1
g_mod_hc:           resq 1
g_mod_deltanet:     resq 1
g_mod_attn:         resq 1
g_mod_moe:          resq 1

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
fn_quant_q8_wave:   resq 1
fn_gemm_q4_tc:      resq 1
fn_hc_up_mix_b:     resq 1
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
%ifdef MODEL_Q2_GGUF
fn_expand_q2:       resq 1
%endif
handles_end:
%ifdef MODEL_Q2_GGUF
q2_graph_peer:      resq 1
q2_graph_head:      resq 1
q2_capturing:       resq 1
%endif
%ifdef MODEL_DUAL_GPU
global g_dual_gpu
global split_layer
g_dual_gpu:         resq 1
split_layer:        resq 1
peer_rt:            resb CU_RT_SIZE
global peer_rt, switch_device
peer_stream:        resq 1
peer_handles:       resb handles_end - g_mod_gemv
%endif

; Reusable kernel launch state
g_lcfg:             resb LAUNCH_CFG_SIZE
g_kargs:            resq 24
g_kptrs:            resq 24

section .text
global engine_load_kernels
global engine_capture_graphs
global engine_forward_token
global qwen4_forward_token
global engine_prefill_chunk
global qwen4_prefill_chunk
global engine_verify_chunk
global engine_predict_head
global engine_launch_head

%ifdef MODEL_DUAL_GPU
extern cuda_init_device, cuda_stream_create, cuda_check_or_die
extern cuCtxEnablePeerAccess, cuCtxSetCurrent, swap_expert_cache, prefill_note_swap
extern init_peer_prefill, swap_peer_prefill
global engine_init_peer
section .rodata
peer_error: db "--dual-gpu requires a host-expert model with at least two layers", 10, 0
peer_access: db "cuCtxEnablePeerAccess (GPU 1 -> GPU 0)", 0
peer_access_back: db "cuCtxEnablePeerAccess (GPU 0 -> GPU 1)", 0
peer_context: db "cuCtxSetCurrent", 0
peer_banner: db "Dual GPU: layer split, GPU 1 starts at layer ", 0
peer_nl: db 10, 0
section .text
engine_init_peer:
    cmp     byte [rel g_dual_gpu], 0
    je      .done
    sub     rsp, 8
    cmp     dword [rel g_expert_cache_mode], EXPERT_RESIDENT_SLAB
    je      .invalid
    mov     eax, [rel g_cfg_nlayers]
    shr     eax, 1
    jz      .invalid
    mov     [rel split_layer], eax
    lea     rdi, [rel peer_rt]
    mov     esi, 1
    call    cuda_init_device
    ; Recurrent state stays in GPU 0's UVA. The second half of the dense
    ; slab is replicated on GPU 1 so its projections do not cross the link.
    ; Each GPU owns its own stream, PTX handles and routed expert LRU.
    mov     rdi, [rel g_engine_rt + CU_RT_CTX]
    xor     esi, esi
    call    cuCtxEnablePeerAccess wrt ..plt
    mov     edi, eax
    lea     rsi, [rel peer_access]
    call    cuda_check_or_die
    call    init_peer_prefill
    call    swap_device
    call    engine_load_kernels
    call    cuda_stream_create
    mov     [rel g_stream], rax
    mov     rdi, [rel g_model_base]
    call    expert_cache_init
    lea     rdi, [rel g_engine_rt]
    call    switch_device
    mov     edi, 2
    lea     rsi, [rel peer_banner]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rel split_layer]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel peer_nl]
    call    write_cstr
%ifdef EXPERIMENTAL_DECODE_PAIR
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .skip_pair
    cmp     qword [rel peer_bytes], 0
    je      .skip_pair
    mov     eax, [rel g_cfg_topk]
    dec     eax
    cmp     eax, PAIR_MAX_TOPK
    jae     .invalid
    mov     rdi, [rel peer_rt + CU_RT_CTX]
    xor     esi, esi
    call    cuCtxEnablePeerAccess wrt ..plt
    mov     edi, eax
    lea     rsi, [rel peer_access_back]
    call    cuda_check_or_die
    call    decode_pair_init
.skip_pair:
%endif
    add     rsp, 8
.done:
    ret
.invalid:
    mov     edi, 2
    lea     rsi, [rel peer_error]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

; Sync g_stream and switch only the active CUDA context without swapping
; device pointer tables, handles, streams, or expert caches.
global set_device_context
set_device_context:
    push    rdi
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    mov     rax, [rsp]
    mov     rdi, [rax + CU_RT_CTX]
    call    cuCtxSetCurrent wrt ..plt
    mov     edi, eax
    lea     rsi, [rel peer_context]
    call    cuda_check_or_die
    pop     rdi
    ret

switch_device:
    push    rdi
    GM_ACTIVE gpu_math_leave
    ; Draining queued kernels is GPU time; only the handoff is switching.
    DT_ENTER DT_GPU_WAIT
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    DT_CALL decode_timing_leave_device
    GM_ACTIVE gpu_math_drained
%ifdef EXPERT_LOOKAHEAD
    ; This card's last kernel has retired. Its LRU and pinned ring still
    ; belong to this context until swap_device installs the other card.
    extern lookahead_release_card
    call    lookahead_release_card
%endif
%ifdef MOE_ACCOUNT
    call    moe_switch
%endif
    mov     rax, [rsp]
    mov     rdi, [rax + CU_RT_CTX]
    call    cuCtxSetCurrent wrt ..plt
    mov     edi, eax
    lea     rsi, [rel peer_context]
    call    cuda_check_or_die
    pop     rdi
global swap_device
swap_device:
    sub     rsp, 8
    call    swap_peer_prefill
    SWAP_DEVICE_BLOCK g_mod_gemv, handles_end, peer_handles
    mov     rax, [rel g_stream]
    mov     rdx, [rel peer_stream]
    mov     [rel peer_stream], rax
    mov     [rel g_stream], rdx
    call    swap_expert_cache
    call    prefill_note_swap
    DT_DEVICE decode_timing_arrive_device
    GM_ACTIVE gpu_math_arrive
    add     rsp, 8
    ret
%ifdef EXPERIMENTAL_DECODE_PAIR
; No serial fence here. Collect timing samples only after the next router
; download, when the previous layer's cross-device join has retired.
global switch_context
switch_context:
    push    rdi
    mov     rax, [rsp]
    mov     rdi, [rax + CU_RT_CTX]
    call    cuCtxSetCurrent wrt ..plt
    mov     edi, eax
    lea     rsi, [rel peer_context]
    call    cuda_check_or_die
    pop     rdi
    jmp     swap_device
%endif
%endif

; PLE and the output head follow the omitted GPU 1 region in the file.
%macro TAIL_SLAB 1
%ifdef MODEL_Q2_GGUF
    extern tail_delta
    mov     rax, [rel tail_delta]
    %1     [rel g_d_slab], rax
%endif
%endmacro

%macro SELECT_LAYER_DEVICE 0
%ifdef MODEL_DUAL_GPU
    cmp     ebp, [rel split_layer]
    jne     %%local
    test    ebp, ebp
    jz      %%local
    lea     rdi, [rel peer_rt]
    call    switch_device
%%local:
%endif
%endmacro

%macro RESTORE_PRIMARY 0
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_dual_gpu], 0
    je      %%primary
    lea     rdi, [rel g_engine_rt]
    call    switch_device
%%primary:
%endif
%endmacro

; ----------------------------------------------------------------------------
; void engine_load_kernels(void)
; JIT-loads all 6 modular PTX libraries and resolves all 59 kernel handles.
; ----------------------------------------------------------------------------
engine_load_kernels:
    push    r15

%macro LOAD_MOD_FN 2
    mov     rdi, r15
    lea     rsi, [rel %1]
    call    cuda_get_fn_raw
    mov     [rel %2], rax
    GM_ARGS gpu_math_register, {lea rdi, [rel %1]}, {mov rsi, rax}
%endmacro

    ; 1. gemv_q4_0.ptx
    lea     rdi, [rel ptx_gemv_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_gemv], rax
    mov     r15, rax
    LOAD_MOD_FN kn_quant_q8,      fn_quant_q8
    LOAD_MOD_FN kn_gemv_dp4a,     fn_gemv_dp4a

    ; 2. gemm_q4_0_tc.ptx
    lea     rdi, [rel ptx_tc_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_tc], rax
    mov     r15, rax
    LOAD_MOD_FN kn_quant_q8_bm,   fn_quant_q8_bm
    LOAD_MOD_FN kn_quant_q8_wave, fn_quant_q8_wave
    LOAD_MOD_FN kn_gemm_q4_tc,    fn_gemm_q4_tc
    LOAD_MOD_FN kn_hc_up_mix_b,   fn_hc_up_mix_b
    LOAD_MOD_FN kn_gemm_q4_narrow, fn_gemm_q4_narrow
    LOAD_MOD_FN kn_moe_bucket,    fn_moe_bucket
    LOAD_MOD_FN kn_moe_gu_tc,     fn_moe_gu_tc
    LOAD_MOD_FN kn_sum,           fn_sum
    LOAD_MOD_FN kn_moe_dn_tc,     fn_moe_dn_tc

    ; 3. hyperconnection.ptx
    lea     rdi, [rel ptx_hc_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_hc], rax
    mov     r15, rax
    LOAD_MOD_FN kn_rmsnorm,       fn_rmsnorm
    LOAD_MOD_FN kn_gemv_f32,      fn_gemv_f32
    LOAD_MOD_FN kn_hc_silu,       fn_hc_silu
    LOAD_MOD_FN kn_hc_mix,        fn_hc_mix
    LOAD_MOD_FN kn_hc_inject,     fn_hc_inject
    LOAD_MOD_FN kn_argmax,        fn_argmax
    LOAD_MOD_FN kn_ple_gate,      fn_ple_gate
    LOAD_MOD_FN kn_vec_add,       fn_vec_add
    LOAD_MOD_FN kn_hc_down_silu,  fn_hc_down_silu
    LOAD_MOD_FN kn_hc_up_mix,     fn_hc_up_mix
    LOAD_MOD_FN kn_rmsnorm_b,     fn_rmsnorm_b
    LOAD_MOD_FN kn_gemm_f32_b,    fn_gemm_f32_b
    LOAD_MOD_FN kn_hc_mix_b,      fn_hc_mix_b
    LOAD_MOD_FN kn_hc_inj_b,      fn_hc_inj_b
    LOAD_MOD_FN kn_ple_gate_b,    fn_ple_gate_b

    ; 4. deltanet.ptx
    lea     rdi, [rel ptx_deltanet_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_deltanet], rax
    mov     r15, rax
    LOAD_MOD_FN kn_rmsnorm_gated, fn_rmsnorm_gated
    LOAD_MOD_FN kn_conv1d,        fn_conv1d
    LOAD_MOD_FN kn_deltanet,      fn_deltanet
    LOAD_MOD_FN kn_deltanet_pf,   fn_deltanet_pf
    LOAD_MOD_FN kn_rmsnorm_g_b,   fn_rmsnorm_g_b
    LOAD_MOD_FN kn_conv1d_b,      fn_conv1d_b
    LOAD_MOD_FN kn_dn_wy_prep,    fn_dn_wy_prep
    LOAD_MOD_FN kn_dn_wy_recur,   fn_dn_wy_recur

    ; 5. rotary.ptx + attention.ptx
    lea     rdi, [rel ptx_attn_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_attn], rax
    mov     r15, rax
    LOAD_MOD_FN kn_rope_kv_q4,    fn_rope_kv_q4
    LOAD_MOD_FN kn_qsa_prep,      fn_qsa_prep
    LOAD_MOD_FN kn_qsa_score,     fn_qsa_score
    LOAD_MOD_FN kn_qsa_topk,      fn_qsa_topk
    LOAD_MOD_FN kn_gqa_q4,        fn_gqa_q4
    LOAD_MOD_FN kn_gqa_splitk,    fn_gqa_splitk
    LOAD_MOD_FN kn_gqa_reduce,    fn_gqa_reduce
    LOAD_MOD_FN kn_rope_kv_b,     fn_rope_kv_b
    LOAD_MOD_FN kn_qsa_prep_b,    fn_qsa_prep_b
    LOAD_MOD_FN kn_qsa_score_b,   fn_qsa_score_b
    LOAD_MOD_FN kn_qsa_topk_b,    fn_qsa_topk_b
    LOAD_MOD_FN kn_gqa_q4_b,      fn_gqa_q4_b
    LOAD_MOD_FN kn_qsa_prep_q16,  fn_qsa_prep_q16
    LOAD_MOD_FN kn_qsa_prep_k,    fn_qsa_prep_k
    LOAD_MOD_FN kn_qsa_score_tc,  fn_qsa_score_tc
    LOAD_MOD_FN kn_qsa_score_blk, fn_qsa_score_blk
    LOAD_MOD_FN kn_qsa_topk_blk,  fn_qsa_topk_blk
    LOAD_MOD_FN kn_gqa_flash_tc,  fn_gqa_flash_tc

    ; 6. moe.ptx
    lea     rdi, [rel ptx_moe_mod]
    call    cuda_load_ptx_mod_raw
    mov     [rel g_mod_moe], rax
    mov     r15, rax
    LOAD_MOD_FN kn_moe_router,    fn_moe_router
    LOAD_MOD_FN kn_moe_gu,        fn_moe_gu
    LOAD_MOD_FN kn_moe_down,      fn_moe_down
    LOAD_MOD_FN kn_swiglu,        fn_swiglu
    LOAD_MOD_FN kn_add_gated,     fn_add_gated
    LOAD_MOD_FN kn_router_quad,   fn_router_quad
    LOAD_MOD_FN kn_swiglu_b,      fn_swiglu_b
    LOAD_MOD_FN kn_moe_rtr_b,     fn_moe_rtr_b
%ifdef MODEL_Q2_GGUF
    LOAD_MOD_FN kn_expand_q2,     fn_expand_q2
%endif
    GM_ARGS gpu_math_load_card, {lea rdi, [rel ptx_fast_mod]}, {lea rsi, [rel ptx_prefill_mod]}

    pop     r15
    ret

%ifdef MODEL_Q2_GGUF
extern g_q2_device
; edi = layer, rsi = selected IDs for decode or NULL for batched prefill.
q2_layer_base:
    mov     eax, edi
    mov     rcx, [rel g_q2_device]
    cmp     eax, Q2_LAYERS / 2
    jb      .local
    sub     eax, Q2_LAYERS / 2
    mov     rcx, [rel g_q2_device + 8]
.local:
    imul    rax, Q2_LAYER_BYTES
    add     rax, rcx
    ret

expand_q2_layer:
    sub     rsp, 8
    call    q2_layer_base
    mov     [rel g_kargs], rax
    mov     [rel g_kargs + 8], rsi
    call    expert_cache_gate_up_ptrs
    mov     [rel g_kargs + 16], rax
    mov     [rel g_kargs + 24], rcx
    mov     qword [rel g_kargs + 32], 0
    mov     edx, [rel g_cfg_topk]
    cmp     qword [rel g_kargs + 8], 0
    jne     .launch
    imul    edx, [rel g_pf_B]
    cmp     edx, Q2_EXPERTS
    jae     .dense
    mov     rax, [rel g_d_pf_moe_tasks]
    mov     [rel g_kargs + 32], rax
    jmp     .launch
.dense:
    mov     edx, Q2_EXPERTS
.launch:
    imul    edx, 3
    mov     rdi, [rel fn_expand_q2]
    mov     esi, Q2_BLOCKS * 4 / 256
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 5
    add     rsp, 8
    jmp     dispatch_kernel
%endif

; ----------------------------------------------------------------------------
; void engine_capture_graphs(void)
; Captures decode (with_lm_head=1) and single-token prefill (with_lm_head=0)
; CUDA Graphs onto g_stream.
; ----------------------------------------------------------------------------
engine_capture_graphs:
%ifdef MODEL_Q2_GGUF
    cmp     dword [rel g_expert_cache_mode], EXPERT_Q2_RESIDENT
    jne     .standard
    ; End each capture before switch_device synchronizes the current stream.
    sub     rsp, 8
    mov     byte [rel q2_capturing], 1
    mov     rdi, [rel g_stream]
    call    cuda_graph_begin
    mov     edi, 1
    call    record_forward_pass
    mov     rdi, [rel g_stream]
    call    cuda_graph_end_instantiate
    mov     [rel q2_graph_head], rax
    mov     byte [rel q2_capturing], 0
    add     rsp, 8
    ret
.standard:
%endif
    cmp     dword [rel g_expert_cache_mode], EXPERT_RESIDENT_SLAB
    je      .capture
    ret
.capture:
    sub     rsp, 8
    mov     rdi, [rel g_stream]
    call    cuda_graph_begin
    mov     edi, 1              ; with_lm_head = 1 (decode graph)
    call    record_forward_pass
    mov     rdi, [rel g_stream]
    call    cuda_graph_end_instantiate
    mov     [rel g_graph_decode], rax

    mov     rdi, [rel g_stream]
    call    cuda_graph_begin
    xor     edi, edi            ; with_lm_head = 0 (prefill graph, skips lm_head)
    call    record_forward_pass
    mov     rdi, [rel g_stream]
    call    cuda_graph_end_instantiate
    mov     [rel g_graph_prefill], rax
    add     rsp, 8
    ret

; Read the active device's row before its scratch buffer is reused. A device
; switch here would also redirect the remaining kernels in this layer.
%macro TRACE_LAYER 4
%ifdef EXPERT_LOOKAHEAD
    extern layer_dump_%1, g_layer_dump
    cmp     byte [rel g_layer_dump], 0
    je      %%done
    mov     edi, ebp
    mov     esi, %2
    mov     rdx, [rel %3]
    mov     ecx, %4
    call    layer_dump_%1
%%done:
%endif
%endmacro

%include "engine_dispatch.inc"
%ifdef EXPERIMENTAL_DECODE_PAIR
%include "decode_pair.inc"
%endif
%include "engine_decode.inc"
%include "engine_prefill.inc"
%include "engine_verify.inc"
