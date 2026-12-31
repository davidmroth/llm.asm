; External model boundary for testing the real worker_main and MOE1 framing.
; One short text segment becomes two tokens. Each forward emits "x".
bits 64
default rel
%include "constants.inc"
%include "moe_account.inc"
%include "decode_timing.inc"

section .data
global g_cfg_max_seq, g_cfg_nlayers, g_cfg_nexp, g_expert_cache_mode
global g_cfg_vocab, g_cfg_eos, g_cfg_hidden, g_exp_key_to_slot
g_cfg_max_seq: dd 524288
g_cfg_nlayers: dd 48
g_cfg_nexp: dd 512
g_expert_cache_mode: dd 1
g_cfg_vocab: dd 250000
g_cfg_eos: dd 248046
g_cfg_hidden: dd 2560
g_exp_key_to_slot: dq slots
slots: dd -1, 0
offsets: dd 0, 0, 1
token: db 'x'
pick: dd 1
tiles: dd 1,0,0,0, 0,0,1,0

section .bss
global g_ctx, g_dual_gpu, g_q2_path, g_pf_capacity
global g_prev_tok1, g_d_logits, g_vision_count, g_vision_grids, g_vision_rows
g_ctx: resb CTX_SIZE
g_dual_gpu: resq 1
g_q2_path: resq 1
pf_installed: resq 1
g_pf_capacity: resq 1
g_prev_tok1: resq 1
g_d_logits: resq 1
g_vision_count: resq 1
g_vision_grids: resq 1
g_vision_rows: resq 1
g_vision_dynamic: resb 1
vision_parked: resb 1
global g_cpu_expert_off
g_cpu_expert_off: resb 1
alignb 8
g_model_base: resq 1

section .text
global engine_init, engine_prepare_positions, engine_reset, engine_prefix
global prefill_consume, engine_forward_token, engine_fit_prefill_chunk
global tok_encode_bpe, engine_snapshot, engine_snapshot_delta, engine_snapshot_layout, cuda_htod, cuda_dtoh
global cuEventCreate, cuEventRecord, cuEventElapsedTime
global expertCache_save
global g_vision_dynamic, g_model_base
global vision_cache_bind, vision_cache_park_gpu1, vision_cache_restore_gpu1
global vision_cache_is_parked
global ple_timing_reset, ple_timing_report_stderr
global gpu_math_begin_reply, gpu_math_end_reply, gpu_math_begin_prefill, gpu_math_end_prefill
gpu_math_begin_prefill:
gpu_math_end_prefill:
gpu_math_begin_reply:
gpu_math_end_reply:
expertCache_save:
ple_timing_reset:
ple_timing_report_stderr:
vision_cache_bind:
    ret
vision_cache_park_gpu1:
    mov byte [vision_parked], 1
    mov eax, 1
    ret
vision_cache_restore_gpu1:
    mov byte [vision_parked], 0
    mov eax, 1
    ret
vision_cache_is_parked:
    movzx eax, byte [vision_parked]
    ret
engine_init:
    lea rax, [offsets]
    mov [g_ctx + CTX_TOK_OFFS_PTR], rax
    lea rax, [token]
    mov [g_ctx + CTX_TOK_BYTES_PTR], rax
    mov qword [g_pf_capacity], 64
engine_prepare_positions:
engine_reset:
engine_prefix:
engine_fit_prefill_chunk:
    xor eax, eax
    ret
tok_encode_bpe:
    mov dword [rdx], 1
    mov dword [rdx + 4], 1
    mov eax, 2
    ret
prefill_consume:
    push rdx
    xor edi, edi
    lea rsi, [tiles]
    call moe_prefill_routes
    pop rax
    ret
engine_forward_token:
    push rdx
    ; The hook must hand every argument register back unchanged.
    mov rcx, 0x1234
    mov r11, 0x5678
    mov rsi, 0x9abc
    DT_ENTER DT_GPU_WAIT
    cmp rcx, 0x1234
    jne broken_hook
    cmp r11, 0x5678
    jne broken_hook
    cmp rsi, 0x9abc
    jne broken_hook
    DT_CALL decode_timing_routed, 4096
    xor edi, edi
    lea rsi, [pick]
    mov edx, 1
    call moe_decode_routes
    pop rdx
    mov eax, 1
    ret
broken_hook:
engine_snapshot:
engine_snapshot_delta:
engine_snapshot_layout:
cuda_htod:
cuda_dtoh:
cuEventCreate:
cuEventRecord:
cuEventElapsedTime:
    ud2
