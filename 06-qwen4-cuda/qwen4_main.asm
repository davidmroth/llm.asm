; ============================================================================
; qwen4_main.asm — Pure x86-64 NASM CLI for Qwen4-35B-A3B on RTX 3090
; Usage:
;   ./build/qwen4-gpu -m <model.asmbin> [--ple <model.ple.bin>]
;                     [-p "<prompt>"] [--raw] [--think] [-n <tokens>]
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cuda_driver.inc"

; --- Qwen4 Chat Template Special Token IDs ---
%define Q4_TOK_ENDOFTEXT    248044
%define Q4_TOK_IM_START     248045
%define Q4_TOK_IM_END       248046
%define Q4_TOK_THINK_S      248068
%define Q4_TOK_THINK_E      248069
%define Q4_TOK_USER         846
%define Q4_TOK_ASSISTANT    74455
%define Q4_TOK_NL           198
%define Q4_TOK_NL2          271

extern sys_clock_ns
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64
extern write_cstr
extern write_u64
extern write_f64_2dp

extern tok_encode_bpe
extern tok_write_stdout

extern qwen4_init
extern qwen4_forward_token
extern g_q4_rt
extern g_cfg_hidden
extern g_cfg_nlayers
extern g_cfg_vocab
extern g_cfg_eos

section .rodata
msg_banner:     db "=== llm.asm Qwen4-35B-A3B Pure NASM + sm_86 PTX Engine ===", 10, 0
msg_usage:      db "Usage: qwen4-gpu -m <model.asmbin> [--ple <ple.bin>] [-p <prompt>] [--raw] [--think] [-n <tokens>]", 10, 0
msg_gpu:        db "GPU 0       : ", 0
msg_cfg:        db "Model       : layers=", 0
msg_cfg2:       db " hidden=", 0
msg_cfg3:       db " vocab=", 0
msg_prefill:    db "Prefill     : ", 0
msg_prefill_u:  db " prompt tokens", 10, 0
msg_gen_hdr:    db "Generated token IDs: ", 0
msg_sp:         db " ", 0
msg_perf:       db 10, "Decode speed: ", 0
msg_perf_u:     db " tok/s (", 0
msg_perf_ms:    db " ms/tok, ", 0
msg_perf_toks:  db " tokens)", 10, 0
msg_nl:         db 10, 0

flag_m:         db "-m", 0
flag_ple:       db "--ple", 0
flag_p:         db "-p", 0
flag_raw:       db "--raw", 0
flag_think:     db "--think", 0
flag_n:         db "-n", 0

align 8
f64_1e9:        dq 1000000000.0
f64_1e6:        dq 1000000.0

section .bss
g_model_path:   resq 1
g_ple_path:     resq 1
g_prompt_str:   resq 1
g_n_tokens:     resq 1
g_raw_mode:     resq 1
g_think_mode:   resq 1
g_prompt_toks:  resd MAX_PROMPT_TOKENS

section .text
global _start

; ----------------------------------------------------------------------------
; uint64 build_qwen4_prompt(const char *prompt, uint32 *out_toks, uint64 max_toks)
; Encodes prompt using Qwen4 BPE + chat template (or raw if g_raw_mode != 0).
; ----------------------------------------------------------------------------
build_qwen4_prompt:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi            ; prompt
    mov     r13, rsi            ; out_toks
    mov     r14, rdx            ; max_toks

    mov     rdi, r12
    call    str_len
    mov     rbx, rax            ; byte len

    cmp     qword [rel g_raw_mode], 0
    jne     .raw

    ; Prefix: <|im_start|> user \n
    mov     dword [r13 + 0], Q4_TOK_IM_START
    mov     dword [r13 + 4], Q4_TOK_USER
    mov     dword [r13 + 8], Q4_TOK_NL

    mov     rdi, r12
    mov     rsi, rbx
    lea     rdx, [r13 + 12]
    lea     rcx, [r14 - 16]
    call    tok_encode_bpe
    lea     rcx, [rax + 3]

    ; Suffix: <|im_end|> \n <|im_start|> assistant \n
    mov     dword [r13 + rcx*4 + 0],  Q4_TOK_IM_END
    mov     dword [r13 + rcx*4 + 4],  Q4_TOK_NL
    mov     dword [r13 + rcx*4 + 8],  Q4_TOK_IM_START
    mov     dword [r13 + rcx*4 + 12], Q4_TOK_ASSISTANT
    mov     dword [r13 + rcx*4 + 16], Q4_TOK_NL
    add     rcx, 5

    cmp     qword [rel g_think_mode], 0
    jne     .ret_rcx
    mov     dword [r13 + rcx*4 + 0],  Q4_TOK_THINK_S
    mov     dword [r13 + rcx*4 + 4],  Q4_TOK_NL2
    mov     dword [r13 + rcx*4 + 8],  Q4_TOK_THINK_E
    mov     dword [r13 + rcx*4 + 12], Q4_TOK_NL2
    add     rcx, 4
.ret_rcx:
    mov     rax, rcx
    jmp     .done

.raw:
    mov     rdi, r12
    mov     rsi, rbx
    mov     rdx, r13
    mov     rcx, r14
    call    tok_encode_bpe

.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

_start:
    mov     r12, [rsp]          ; argc
    lea     r13, [rsp + 8]      ; argv
    and     rsp, -16

    mov     qword [rel g_n_tokens], 64
    mov     r14, 1
.arg_lp:
    cmp     r14, r12
    jge     .args_done
    mov     rbx, [r13 + r14 * 8]

    mov     rdi, rbx
    lea     rsi, [rel flag_m]
    call    str_eq
    test    eax, eax
    jnz     .opt_m

    mov     rdi, rbx
    lea     rsi, [rel flag_ple]
    call    str_eq
    test    eax, eax
    jnz     .opt_ple

    mov     rdi, rbx
    lea     rsi, [rel flag_p]
    call    str_eq
    test    eax, eax
    jnz     .opt_p

    mov     rdi, rbx
    lea     rsi, [rel flag_raw]
    call    str_eq
    test    eax, eax
    jnz     .opt_raw

    mov     rdi, rbx
    lea     rsi, [rel flag_think]
    call    str_eq
    test    eax, eax
    jnz     .opt_think

    mov     rdi, rbx
    lea     rsi, [rel flag_n]
    call    str_eq
    test    eax, eax
    jnz     .opt_n

    inc     r14
    jmp     .arg_lp

.opt_m:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rax, [r13 + r14 * 8]
    mov     [rel g_model_path], rax
    inc     r14
    jmp     .arg_lp

.opt_ple:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rax, [r13 + r14 * 8]
    mov     [rel g_ple_path], rax
    inc     r14
    jmp     .arg_lp

.opt_p:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rax, [r13 + r14 * 8]
    mov     [rel g_prompt_str], rax
    inc     r14
    jmp     .arg_lp

.opt_raw:
    mov     qword [rel g_raw_mode], 1
    inc     r14
    jmp     .arg_lp

.opt_think:
    mov     qword [rel g_think_mode], 1
    inc     r14
    jmp     .arg_lp

.opt_n:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_u64
    mov     [rel g_n_tokens], rax
    inc     r14
    jmp     .arg_lp

.args_done:
    cmp     qword [rel g_model_path], 0
    je      .usage

    mov     edi, 1
    lea     rsi, [rel msg_banner]
    call    write_cstr

    mov     rdi, [rel g_model_path]
    mov     rsi, [rel g_ple_path]
    mov     edx, 2048
    call    qwen4_init

    mov     edi, 1
    lea     rsi, [rel msg_gpu]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel g_q4_rt + CU_RT_DEV_NAME]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

    mov     edi, 1
    lea     rsi, [rel msg_cfg]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_cfg_nlayers]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_cfg2]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_cfg_hidden]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_cfg3]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_cfg_vocab]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

    ; Check if prompt was given
    cmp     qword [rel g_prompt_str], 0
    je      .bench_mode

    ; --- Text Prompt Mode (BPE encode -> prefill -> stream UTF-8 decode) ---
    mov     rdi, [rel g_prompt_str]
    lea     rsi, [rel g_prompt_toks]
    mov     rdx, MAX_PROMPT_TOKENS
    call    build_qwen4_prompt
    mov     r12, rax            ; n_prompt

    mov     edi, 1
    lea     rsi, [rel msg_prefill]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r12
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_prefill_u]
    call    write_cstr

    ; Prefill prompt tokens 0..n_prompt-1 (skip lm_head on all except last token!)
    xor     r14d, r14d          ; pos = 0
    lea     r13, [rel g_prompt_toks]
.prefill_lp:
    cmp     r14, r12
    jge     .start_decode
    mov     edi, [r13 + r14 * 4]
    mov     esi, r14d
    lea     rax, [r14 + 1]
    xor     edx, edx
    cmp     rax, r12
    sete    dl                  ; compute_logits = (pos == n_prompt - 1)
    call    qwen4_forward_token
    mov     ebx, eax
    inc     r14
    jmp     .prefill_lp

.start_decode:
    call    sys_clock_ns
    mov     r15, rax            ; t0_ns
    xor     r13, r13            ; gen_count = 0

.dec_lp:
    cmp     r13, [rel g_n_tokens]
    jge     .print_perf
    cmp     ebx, Q4_TOK_IM_END
    je      .print_perf
    cmp     ebx, Q4_TOK_ENDOFTEXT
    je      .print_perf
    cmp     ebx, [rel g_cfg_eos]
    je      .print_perf

    mov     edi, ebx
    call    tok_write_stdout

    inc     r13
    cmp     r13, [rel g_n_tokens]
    jge     .print_perf

    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1              ; compute_logits = 1
    call    qwen4_forward_token
    mov     ebx, eax
    inc     r14
    jmp     .dec_lp

.bench_mode:
    ; Warmup 1 token
    mov     edi, 1
    xor     esi, esi
    mov     edx, 1
    call    qwen4_forward_token
    mov     ebx, eax

    mov     edi, 1
    lea     rsi, [rel msg_gen_hdr]
    call    write_cstr

    call    sys_clock_ns
    mov     r15, rax
    mov     r14d, 1
    xor     r13, r13
.gen_lp:
    cmp     r13, [rel g_n_tokens]
    jge     .print_perf
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    qwen4_forward_token
    mov     ebx, eax
    mov     edi, 1
    mov     esi, ebx
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_sp]
    call    write_cstr
    inc     r13
    inc     r14
    jmp     .gen_lp

.print_perf:
    call    sys_clock_ns
    sub     rax, r15            ; elapsed_ns
    test    r13, r13
    jz      .exit_ok

    cvtsi2sd xmm1, rax
    cvtsi2sd xmm2, r13
    movsd   xmm0, xmm2
    mulsd   xmm0, [rel f64_1e9]
    divsd   xmm0, xmm1          ; tok/s

    movsd   xmm3, xmm1
    divsd   xmm3, xmm2
    divsd   xmm3, [rel f64_1e6] ; ms/tok

    sub     rsp, 16
    movsd   [rsp + 0], xmm0
    movsd   [rsp + 8], xmm3

    mov     edi, 1
    lea     rsi, [rel msg_perf]
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp + 0]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_perf_u]
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp + 8]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_perf_ms]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r13
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_perf_toks]
    call    write_cstr
    add     rsp, 16

.exit_ok:
    xor     edi, edi
    call    sys_exit_group

.usage:
    mov     edi, 2
    lea     rsi, [rel msg_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
