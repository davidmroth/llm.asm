; Execute the real replay, residual-copy and output-head orchestration. Only
; the model/CUDA boundary is replaced; every boundary checks its incoming ABI.
bits 64
default rel
%include "model_format.inc"
%define MODEL_Q2_GGUF 1

%macro TAIL_SLAB 1
%endmacro

%macro CHECK_ABI 0
    test rsp, 8
    jnz %%aligned
    ud2
%%aligned:
%endmacro

section .bss
model: resb 4096
rows: resd 9 * 4
final_rows: resd 9 * 4
global peer_bytes
peer_bytes: resq 1
residual: resd 4
g_kargs: resq 3
g_out_tok_host: resd 1
g_stream: resq 1
g_d_x: resq 1
g_d_logits: resq 1
g_d_out_tok: resq 1
g_cfg_hidden: resd 1
g_cfg_vocab: resd 1
g_off_final_hc: resq 1
g_off_lm_wq: resq 1
g_off_lm_ws: resq 1
fn_argmax: resq 1

section .data
g_cfg_hc_d: dd 4
g_pf_capacity: dq 9
g_model_base: dq model
g_d_pf_h: dq rows
g_d_h: dq residual

section .text
extern record_prefill, record_forward
%include "oracle_replay.inc"
%include "engine_verify.inc"

engine_forward_token:
    CHECK_ABI
    jmp record_forward
engine_prefill_chunk:
    CHECK_ABI
    lea rcx, [rows]
    cmp qword [peer_bytes], 0
    je .ready
    lea rcx, [final_rows]
    mov dword [rows], -1
.ready:
    jmp record_prefill
peer_prefill_input:
    CHECK_ABI
    lea rdi, [rows]
    lea rsi, [final_rows]
    mov ecx, 9 * 4
    rep movsd
    ret
run_hc_mix:
run_gemv_q4:
dispatch_kernel:
cuda_check_or_die:
cuda_stream_sync:
    CHECK_ABI
    ret
cuda_dtoh_async:
    CHECK_ABI
    mov eax, [residual]
    mov [rdi], eax
    ret
