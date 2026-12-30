; Execute the worker scheduler against a deterministic two-stream CUDA boundary.
bits 64
default rel
%define MODEL_DUAL_GPU 1
%include "expert_dma.inc"
extern g_cfg_hidden, g_cfg_nlayers, g_cfg_topk, split_layer
extern g_d_xq, g_d_xmeta, g_d_y, g_d_exp_ids, g_d_exp_w, g_stream
extern g_engine_rt, peer_rt, cuda_htod_async, cuda_dtoh_async
extern cuda_stream_sync, cuda_check_or_die, run_vec_add
extern moe_parallel, moe_collect, test_switch, test_launch
%include "decode_pair.inc"

; Convert the engine's internal register contract to SysV at the boundary.
run_routed_experts:
    mov     rsi, r13
    mov     edx, ebp
    jmp     test_launch

switch_context:
    lea     rsi, [rsp + 8]
    and     esi, 15
    jmp     test_switch
