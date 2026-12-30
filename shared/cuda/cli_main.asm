; ============================================================================
; cli_main.asm — Pure x86-64 NASM CLI for Hybrid MoE CUDA/PTX Inference Engines
; Parameterized via model.inc (MODEL_BANNER_STR, MODEL_BIN_NAME, token IDs).
; Usage:
;   ./build/<bin> -m <model.asmbin> [--ple <model.ple.bin>]
;                 [-p "<prompt>"] [--raw] [--think] [-n <tokens>]
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cuda_driver.inc"
%include "model.inc"
%include "moe_account.inc"

%ifndef MODEL_BANNER_STR
    %define MODEL_BANNER_STR "=== llm.asm Hybrid MoE Pure NASM + sm_86 PTX Engine ==="
%endif
%ifndef MODEL_BIN_NAME
    %define MODEL_BIN_NAME "qwen4-gpu"
%endif

extern sys_clock_ns
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_close
extern pf_profile, pf_reference
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64
extern write_cstr
extern write_u64
extern moe_enabled, moe_reply, moe_reset, moe_begin, moe_end, moe_collect, moe_parallel
extern ple_timing_reset, ple_timing_report_stderr
extern write_f64_2dp

extern tok_encode_bpe
extern g_ctx
extern tok_write_stdout

extern engine_init
extern engine_forward_token
extern engine_reset
extern engine_verify_chunk
%include "prefill.inc"
extern prefill_zero_recurrent
extern g_pf_capacity
extern g_pf_chunk_limit
extern g_engine_rt
extern g_cfg_hidden
extern g_cfg_nlayers
extern g_cfg_vocab
extern g_cfg_eos
extern g_cfg_max_seq
extern g_expert_cache_mode
extern g_expert_cache_budget_mb
extern g_expert_cache_slots
extern g_expert_cache_total
extern g_expert_cache_bytes
extern g_expert_cache_hits
extern g_expert_cache_misses

section .rodata
msg_banner:     db MODEL_BANNER_STR, 10, 0
msg_usage:      db "Usage: ", MODEL_BIN_NAME, " -m <model.asmbin> [--ple <ple.bin>] [-c <ctx>] [--expert-cache-mb <MB>] [-p <prompt> | --prompt-file <path> | --bench-prefill <N>]"
%ifdef MODEL_DUAL_GPU
                db " [--dual-gpu] [--profile-prefill]"
%else
                db " [--profile-prefill]"
%endif
%ifdef MODEL_Q2_GGUF
                db " [--q2-gguf <first-shard.gguf>]"
%endif
                db " [--reference-prefill] [--serial-prefill] [--gpu-experts-only]"
%ifdef MODEL_DUAL_GPU
                db " [--dump-residual] [--dump-layer-residual]"
%endif
%ifdef EXPERT_LOOKAHEAD
                db " [--batched-verify]"
%endif
                db 10
%ifdef EXPERT_LOOKAHEAD
                db " --dual-gpu (--bench-prefill <N> | --token-file <path> [--restore-checkpoint <path> --cached <N>]) (--expert-lookahead | --grouped-lookahead | --exact-lookahead) [-n <tokens>]", 10, 0
%else
                db " [--raw] [--think] [--force-tokens] [--oracle-verify] [-n <tokens>]", 10, 0
%endif
%ifdef MODEL_Q2_GGUF
extern g_q2_path
flag_q2: db "--q2-gguf", 0
msg_q2: db "Experts     : Q2_0 GGUF, all 24576 resident across two GPUs", 10, 0
%endif
flag_file: db "--prompt-file",0
flag_profile: db "--profile-prefill",0
flag_reference: db "--reference-prefill",0
flag_serial: db "--serial-prefill",0
flag_gpu_experts: db "--gpu-experts-only",0
%ifdef MODEL_DUAL_GPU
flag_dump: db "--dump-residual",0
flag_layer_dump: db "--dump-layer-residual",0
extern g_pf_dump
extern g_layer_dump
extern layer_dump_set_origin
%endif
%ifdef EXPERT_LOOKAHEAD
flag_batched_verify: db "--batched-verify",0
extern g_force_batched_verify
extern lookahead_exact
extern g_ram_decode_prefetches, g_ram_prefill_prefetches
extern g_ram_prefetch_hits, g_ram_prefetch_wasted
extern cli_live_mode
msg_ram_decode: db "Decode RAM prefetch: ",0
msg_ram_prefill: db " prefill=",0
msg_ram_hits: db " hits=",0
msg_ram_wasted: db " wasted=",0
msg_ids_hdr: db "Generated token IDs: ",0
%endif
extern g_pf_force_serial
extern g_cpu_expert_off
msg_encode: db "Prompt encoding ms: ",0
msg_input: db "[ERR] Cannot read prompt, empty input, or prompt exceeds 4 MiB or context capacity",10,0
msg_gpu:        db "GPU 0       : ", 0
msg_cfg:        db "Model       : layers=", 0
msg_cfg2:       db " hidden=", 0
msg_cfg3:       db " vocab=", 0
msg_ctx:        db "Context     : ", 0
msg_chunk:      db "Chunk size  : ", 0
msg_ctx_u:      db " tokens (Q4_0 KV + QSA sparse)", 10, 0
msg_prefill:    db "Prefill     : ", 0
msg_fill:       db "Resident fill: ", 0
msg_fill_u:     db " ms", 10, 0
msg_prefill_u:  db " prompt tokens (", 0
msg_prefill_u2: db " tok/s, TTFT ", 0
msg_prefill_u3: db " ms)", 10, 0
msg_stages:     db "Stages ns   : ", 0
msg_write0:     db "Write GPU 0 ns: ", 0
msg_write1:     db "Write GPU 1 ns: ", 0
msg_stage_sp:   db " ", 0
msg_stage_nl:   db 10, 0
msg_cold_token: db "Cold token: ", 0
msg_cold_parallel: db "Cold parallel: ", 0
msg_warm_parallel: db "Warm parallel: ", 0
msg_first:      db "First token: ", 0
msg_gen_hdr:    db "Generated token IDs: ", 0
msg_sp:         db " ", 0
msg_perf:       db 10, "Decode speed: ", 0
msg_perf_u:     db " tok/s (", 0
msg_perf_ms:    db " ms/tok, ", 0
msg_perf_toks:  db " tokens)", 10, 0
msg_exp_hdr:    db "Expert cache: ", 0
msg_exp_slash:  db "/", 0
msg_exp_mid:    db " experts (", 0
msg_exp_pct:    db "% resident, ", 0
msg_exp_mib:    db " MiB VRAM)", 10, 0
msg_hits_hdr:   db "Expert hits : ", 0
msg_hits_pct:   db "% (", 0
msg_hits_comma: db ", ", 0
msg_hits_tail:  db " HtoD loads)", 10, 0
%ifdef EXPERIMENTAL_DECODE_PAIR
msg_pair_hdr:   db "Pair routes : gpu0 ", 0
msg_pair_mid:   db " gpu1 ", 0
extern pair_route_gpu0, pair_route_gpu1, decode_pair_reset_routes
%endif
msg_nl:         db 10, 0

flag_m:         db "-m", 0
flag_ple:       db "--ple", 0
flag_c:         db "-c", 0
flag_ctx:       db "--ctx", 0
flag_exp_mb:    db "--expert-cache-mb", 0
%ifdef MODEL_DUAL_GPU
extern g_dual_gpu
flag_dual:      db "--dual-gpu", 0
%endif
flag_p:         db "-p", 0
flag_bench_pre: db "--bench-prefill", 0
flag_raw:       db "--raw", 0
flag_think:     db "--think", 0
flag_force:     db "--force-tokens", 0
%ifdef EXPERT_LOOKAHEAD
extern report_draft
flag_oracle:    db "--expert-lookahead", 0
flag_grouped:   db "--grouped-lookahead", 0
flag_exact:     db "--exact-lookahead", 0
flag_tokens:    db "--token-file", 0
flag_restore:   db "--restore-checkpoint", 0
flag_cached:    db "--cached", 0
extern cli_load_token_file, cli_restore_checkpoint, cli_save_decode_state
extern cli_load_decode_state, cli_decode_snapshot_path, cli_live_mode
%else
flag_oracle:    db "--oracle-verify", 0
%endif
flag_n:         db "-n", 0

align 8
f64_1e9:        dq 1000000000.0
f64_1e6:        dq 1000000.0
f64_100:        dq 100.0
f64_mib:        dq 1048576.0

section .bss
g_model_path:   resq 1
g_ple_path:     resq 1
g_prompt_str:   resq 1
g_max_seq:      resq 1
g_bench_prefill: resq 1
g_first_token:  resd 1
g_have_first:   resb 1
bench_pass:     resb 1
g_n_tokens:     resq 1
g_raw_mode:     resq 1
g_think_mode:   resq 1
g_force_tokens: resq 1
g_oracle_mode:  resq 1
%define ORACLE_MAX_TOKENS 4096
g_oracle_toks:  resd ORACLE_MAX_TOKENS
%ifdef EXPERT_LOOKAHEAD
g_token_file:   resq 1
g_restore_path: resq 1
g_cached_depth: resq 1
%endif
g_t0_ns:        resq 1
%define PROMPT_BYTES (4 * 1024 * 1024)
g_file_path: resq 1
g_file_stat: resb STAT_SIZE
g_prompt_toks:  resd PROMPT_BYTES + 16
g_bp_chunk_toks: resd PF_MAX_B * PF_WINDOWS
%include "prompt_bpe.inc"

section .text
global _start

; ----------------------------------------------------------------------------
; build_chat_prompt(prompt, out_toks, capacity, byte_length)
; Encodes prompt using BPE + chat template (or raw if g_raw_mode != 0).
; ----------------------------------------------------------------------------
build_chat_prompt:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi            ; prompt
    mov     r13, rsi            ; out_toks
    mov     r14, rdx            ; max_toks

    mov     rbx, rcx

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
    call    encode_prompt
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
    call    encode_prompt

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
    mov     qword [rel g_max_seq], -1
    mov     r14, 1
.arg_lp:
    cmp     r14, r12
    jge     .args_done
    mov     rbx, [r13 + r14 * 8]
%ifdef MODEL_Q2_GGUF
    mov     rdi, rbx
    lea     rsi, [rel flag_q2]
    call    str_eq
    test    eax, eax
    jz      .not_q2
    inc     r14
    cmp     r14, r12
    jae     .usage
    mov     rax, [r13 + r14 * 8]
    mov     [rel g_q2_path], rax
    mov     byte [rel g_dual_gpu], 1
    inc     r14
    jmp     .arg_lp
.not_q2:
%endif
%ifdef MODEL_DUAL_GPU
    mov     rdi, rbx
    lea     rsi, [rel flag_dual]
    call    str_eq
    test    eax, eax
    jz      .not_dual
    mov     byte [rel g_dual_gpu], 1
    inc     r14
    jmp     .arg_lp
.not_dual:
%endif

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
    lea     rsi, [rel flag_c]
    call    str_eq
    test    eax, eax
    jnz     .opt_c

    mov     rdi, rbx
    lea     rsi, [rel flag_ctx]
    call    str_eq
    test    eax, eax
    jnz     .opt_c

    mov     rdi, rbx
    lea     rsi, [rel flag_exp_mb]
    call    str_eq
    test    eax, eax
    jnz     .opt_exp_mb

    mov     rdi, rbx
    lea     rsi, [rel flag_p]
    call    str_eq
    test    eax, eax
    jnz     .opt_p

    mov     rdi, rbx
    lea     rsi, [rel flag_profile]
    call    str_eq
    test    eax, eax
    jnz     .opt_profile
    mov     rdi, rbx
    lea     rsi, [rel flag_reference]
    call    str_eq
    test    eax, eax
    jnz     .opt_reference
    mov     rdi, rbx
    lea     rsi, [rel flag_serial]
    call    str_eq
    test    eax, eax
    jnz     .opt_serial
    mov     rdi, rbx
    lea     rsi, [rel flag_gpu_experts]
    call    str_eq
    test    eax, eax
    jnz     .opt_gpu_experts
%ifdef MODEL_DUAL_GPU
    mov     rdi, rbx
    lea     rsi, [rel flag_dump]
    call    str_eq
    test    eax, eax
    jnz     .opt_dump
    mov     rdi, rbx
    lea     rsi, [rel flag_layer_dump]
    call    str_eq
    test    eax, eax
    jnz     .opt_layer_dump
%endif
%ifdef EXPERT_LOOKAHEAD
    mov     rdi, rbx
    lea     rsi, [rel flag_batched_verify]
    call    str_eq
    test    eax, eax
    jnz     .opt_batched_verify
%endif
    mov     rdi, rbx
    lea     rsi, [rel flag_file]
    call    str_eq
    test    eax, eax
    jnz     .opt_file
    mov     rdi, rbx
    lea     rsi, [rel flag_bench_pre]
    call    str_eq
    test    eax, eax
    jnz     .opt_bench_pre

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
    lea     rsi, [rel flag_force]
    call    str_eq
    test    eax, eax
    jnz     .opt_force

    mov     rdi, rbx
    lea     rsi, [rel flag_oracle]
    call    str_eq
    test    eax, eax
    jnz     .opt_oracle
%ifdef EXPERT_LOOKAHEAD
    mov     rdi, rbx
    lea     rsi, [rel flag_grouped]
    call    str_eq
    test    eax, eax
    jnz     .opt_grouped
    mov     rdi, rbx
    lea     rsi, [rel flag_exact]
    call    str_eq
    test    eax, eax
    jnz     .opt_exact
    mov     rdi, rbx
    lea     rsi, [rel flag_tokens]
    call    str_eq
    test    eax, eax
    jnz     .opt_tokens
    mov     rdi, rbx
    lea     rsi, [rel flag_restore]
    call    str_eq
    test    eax, eax
    jnz     .opt_restore
    mov     rdi, rbx
    lea     rsi, [rel flag_cached]
    call    str_eq
    test    eax, eax
    jnz     .opt_cached
%endif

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

.opt_c:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_u64
    mov     [rel g_max_seq], rax
    inc     r14
    jmp     .arg_lp

.opt_exp_mb:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_u64
    mov     [rel g_expert_cache_budget_mb], rax
    inc     r14
    jmp     .arg_lp

.opt_profile:
    mov     byte [rel pf_profile], 1
    inc     r14
    jmp     .arg_lp
.opt_reference:
    mov     byte [rel pf_reference], 1
    inc     r14
    jmp     .arg_lp
.opt_serial:
    mov     byte [rel g_pf_force_serial], 1
    inc     r14
    jmp     .arg_lp
.opt_gpu_experts:
    mov     byte [rel g_cpu_expert_off], 1
    inc     r14
    jmp     .arg_lp
%ifdef MODEL_DUAL_GPU
.opt_dump:
    mov     byte [rel g_pf_dump], 1
    inc     r14
    jmp     .arg_lp
.opt_layer_dump:
    mov     byte [rel g_layer_dump], 1
    inc     r14
    jmp     .arg_lp
%endif
%ifdef EXPERT_LOOKAHEAD
.opt_batched_verify:
    mov     byte [rel g_force_batched_verify], 1
    inc     r14
    jmp     .arg_lp
%endif
.opt_file:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rax, [r13 + r14 * 8]
    mov     [rel g_file_path], rax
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

.opt_bench_pre:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_u64
    mov     [rel g_bench_prefill], rax
    inc     r14
    jmp     .arg_lp

%ifdef EXPERT_LOOKAHEAD
.opt_tokens:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rax, [r13 + r14 * 8]
    mov     [rel g_token_file], rax
    inc     r14
    jmp     .arg_lp
.opt_restore:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rax, [r13 + r14 * 8]
    mov     [rel g_restore_path], rax
    inc     r14
    jmp     .arg_lp
.opt_cached:
    inc     r14
    cmp     r14, r12
    jge     .usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_u64
    mov     [rel g_cached_depth], rax
    inc     r14
    jmp     .arg_lp
%endif

.opt_raw:
    mov     qword [rel g_raw_mode], 1
    inc     r14
    jmp     .arg_lp

.opt_think:
    mov     qword [rel g_think_mode], 1
    inc     r14
    jmp     .arg_lp

.opt_force:
    mov     qword [rel g_force_tokens], 1
    inc     r14
    jmp     .arg_lp

%ifdef EXPERT_LOOKAHEAD
.opt_exact:
    mov     byte [rel g_cpu_expert_off], 1
    mov     qword [rel g_oracle_mode], 3
    jmp     .opt_force
.opt_grouped:
    ; The grouped trace covers every routed expert, not a CPU/GPU subset.
    mov     byte [rel g_cpu_expert_off], 1
    mov     qword [rel g_oracle_mode], 2
    jmp     .opt_force
%endif
.opt_oracle:
    mov     qword [rel g_oracle_mode], 1
    jmp     .opt_force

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
    cmp     qword [rel g_max_seq], -1
    jne     .ctx_ready
    mov     qword [rel g_max_seq], 524288
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel g_q2_path], 0
    je      .ctx_ready
    mov     qword [rel g_max_seq], Q2_NATIVE_CTX
%endif
.ctx_ready:
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel g_q2_path], 0
    je      .check_profile
    cmp     qword [rel g_max_seq], Q2_EXTENDED_CTX
    ja      .usage
    cmp     qword [rel g_max_seq], 0
    je      .usage
    cmp     qword [rel g_expert_cache_budget_mb], 0
    jne     .usage
.check_profile:
%endif
    cmp     qword [rel g_file_path], 0
    je      .check_model
    cmp     qword [rel g_prompt_str], 0
    jne     .usage
    cmp     qword [rel g_bench_prefill], 0
    jne     .usage
.check_model:
    cmp     qword [rel g_model_path], 0
    je      .usage
    cmp     qword [rel g_oracle_mode], 0
    je      .validated
%ifdef EXPERT_LOOKAHEAD
    cmp     byte [rel g_dual_gpu], 1
    jne     .usage
%endif
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel g_q2_path], 0
    jne     .usage
%endif
    cmp     qword [rel g_prompt_str], 0
    jne     .usage
    mov     rax, [rel g_n_tokens]
    cmp     rax, 2
    jb      .usage
    cmp     rax, ORACLE_MAX_TOKENS
    ja      .usage
%ifdef EXPERT_LOOKAHEAD
    cmp     qword [rel g_token_file], 0
    jne     .live_prompt
%endif
    cmp     qword [rel g_bench_prefill], 0
    je      .usage
    jmp     .prompt_fits
%ifdef EXPERT_LOOKAHEAD
.live_prompt:
    cmp     qword [rel g_bench_prefill], 0
    jne     .usage
    cmp     qword [rel g_restore_path], 0
    je      .live_cached_ok
    mov     rax, [rel g_cached_depth]
    test    rax, rax
    jz      .usage
    test    rax, 255
    jnz     .usage
.live_cached_ok:
%endif
.prompt_fits:
    mov     rax, [rel g_n_tokens]
    dec     rax
    add     rax, [rel g_bench_prefill]
    jc      .usage
    cmp     rax, [rel g_max_seq]
    ja      .usage
.validated:

    mov     edi, 1
    lea     rsi, [rel msg_banner]
    call    write_cstr

    mov     rax, [rel g_bench_prefill]
    cmp     rax, 4096
    jbe     .chunk_limit_default
    cmp     rax, PF_MAX_B
    jbe     .chunk_limit_store
    mov     eax, PF_MAX_B
    jmp     .chunk_limit_store
.chunk_limit_default:
    mov     eax, 4096
.chunk_limit_store:
    mov     [rel g_pf_chunk_limit], rax

    mov     rdi, [rel g_model_path]
    mov     rsi, [rel g_ple_path]
    mov     edx, [rel g_max_seq]
    call    engine_init

    mov     edi, 1
    lea     rsi, [rel msg_gpu]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel g_engine_rt + CU_RT_DEV_NAME]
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

    mov     edi, 1
    lea     rsi, [rel msg_ctx]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_cfg_max_seq]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_ctx_u]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_chunk]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_pf_capacity]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

%ifdef MODEL_Q2_GGUF
    cmp     qword [rel g_q2_path], 0
    je      .cache_banner
    mov     edi, 1
    lea     rsi, [rel msg_q2]
    call    write_cstr
    jmp     .skip_exp_banner
.cache_banner:
%endif
    cmp     dword [rel g_expert_cache_mode], 0
    je      .skip_exp_banner
    mov     edi, 1
    lea     rsi, [rel msg_exp_hdr]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_expert_cache_slots]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_exp_slash]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_expert_cache_total]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_exp_mid]
    call    write_cstr
    cvtsi2sd xmm0, qword [rel g_expert_cache_slots]
    mulsd   xmm0, [rel f64_100]
    cvtsi2sd xmm1, qword [rel g_expert_cache_total]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_exp_pct]
    call    write_cstr
    cvtsi2sd xmm0, qword [rel g_expert_cache_bytes]
    divsd   xmm0, [rel f64_mib]
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_exp_mib]
    call    write_cstr
.skip_exp_banner:

    ; Check if --bench-prefill <N>, --token-file, or -p <prompt> was given
%ifdef EXPERT_LOOKAHEAD
    cmp     qword [rel g_token_file], 0
    jne     .live_token_mode
%endif
    cmp     qword [rel g_bench_prefill], 0
    jne     .bench_prefill_mode
    mov     rdi, [rel g_file_path]
    test    rdi, rdi
    jz      .inline_prompt
    call    sys_openat_ro
    test    rax, rax
    js      .bad_input
    mov     rbx, rax
    mov     rdi, rbx
    lea     rsi, [rel g_file_stat]
    call    sys_fstat
    test    rax, rax
    jnz     .bad_input
    mov     rdi, [rel g_file_stat + STAT_ST_SIZE]
    cmp     rdi, PROMPT_BYTES
    ja      .bad_input
    mov     rsi, rbx
    call    sys_mmap_file
    test    rax, rax
    js      .bad_input
    mov     [rel g_prompt_str], rax
    mov     rdi, rbx
    call    sys_close
    mov     rcx, [rel g_file_stat + STAT_ST_SIZE]
    jmp     .encode
.inline_prompt:
    mov     rdi, [rel g_prompt_str]
    test    rdi, rdi
    jz      .bench_mode
    call    str_len
    mov     rcx, rax
.encode:
    test    rcx, rcx
    jz      .bad_input
    cmp     rcx, PROMPT_BYTES
    ja      .bad_input
    mov     rbx, rcx
    call    sys_clock_ns
    mov     [rel g_t0_ns], rax
    mov     rcx, rbx

    ; --- Text Prompt Mode (BPE encode -> prefill -> stream UTF-8 decode) ---
    mov     rdi, [rel g_prompt_str]
    lea     rsi, [rel g_prompt_toks]
    mov     rdx, PROMPT_BYTES + 16
    call    build_chat_prompt
    mov     r12, rax            ; n_prompt
    call    sys_clock_ns
    sub     rax, [rel g_t0_ns]
    mov     rbx, rax
    mov     edi, 2
    lea     rsi, [rel msg_encode]
    call    write_cstr
    mov     edi, 2
    cvtsi2sd xmm0, rbx
    divsd   xmm0, [rel f64_1e6]
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr
    mov     ecx, [rel g_cfg_max_seq]
    sub     rcx, [rel g_n_tokens]
    jc      .bad_input
    cmp     r12, rcx
    ja      .bad_input

    ; Reserve the last token for logits.
    call    sys_clock_ns
    mov     [rel g_t0_ns], rax
    xor     r14d, r14d          ; pos = 0
    lea     r13, [rel g_prompt_toks]
    lea     r15, [r12 - 1]      ; batch_limit = n_prompt - 1
.prefill_lp:
    cmp     r14, r15
    jge     .prefill_last
    mov     rax, r15
    sub     rax, r14
    lea     rdi, [r13 + r14 * 4]
    mov     esi, r14d
    mov     edx, eax
    call    prefill_consume
    test    rax, rax
    jz      .bad_input
    add     r14, rax
    jmp     .prefill_lp

.prefill_last:
    cmp     r14, r12
    jge     .prefill_done
    mov     edi, [r13 + r14 * 4]
    mov     esi, r14d
    mov     edx, 1
    call    engine_forward_token
    mov     ebx, eax
    mov     [rel g_first_token], eax
    mov     byte [rel g_have_first], 1
    jmp     .prefill_done

%ifdef EXPERT_LOOKAHEAD
.live_token_mode:
    mov     byte [rel moe_enabled], 1
    call    moe_reset
    xor     edi, edi
    call    moe_begin
    mov     rdi, [rel g_token_file]
    lea     rsi, [rel g_prompt_toks]
    mov     edx, 1048576
    call    cli_load_token_file
    cmp     eax, 2
    jl      .bad_input
    mov     r12d, eax
    mov     [rel g_bench_prefill], r12
    mov     dword [rel cli_live_mode], 1
    mov     rax, [rel g_n_tokens]
    dec     rax
    add     rax, r12
    cmp     rax, [rel g_max_seq]
    ja      .bad_input
    call    sys_clock_ns
    mov     [rel g_t0_ns], rax
    call    cli_live_first
    mov     ebx, eax
    mov     [rel g_first_token], eax
    mov     byte [rel g_have_first], 1
    mov     edi, r12d
    call    cli_save_live_state
    test    eax, eax
    jnz     .bad_input
    jmp     .prefill_done
%endif

.bench_prefill_mode:
    mov     r12, [rel g_bench_prefill]
    mov     byte [rel bench_pass], 0
    call    ple_timing_reset
    call    sys_clock_ns
    mov     [rel g_t0_ns], rax
.bp_run:
    call    cli_bench_first
    mov     ebx, eax
    mov     [rel g_first_token], eax
    mov     byte [rel g_have_first], 1
    cmp     byte [rel bench_pass], 0
    jne     .prefill_done
    call    ple_timing_report_stderr
    call    sys_clock_ns
    sub     rax, [rel g_t0_ns]
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     r13, rax
    mov     edi, 1
    lea     rsi, [rel msg_fill]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r13
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_fill_u]
    call    write_cstr
    lea     rsi, [rel msg_cold_token]
    call    print_first_token
    lea     rsi, [rel msg_cold_parallel]
    call    print_parallel
    call    prefill_zero_recurrent
    mov     qword [rel g_expert_cache_hits], 0
    mov     qword [rel g_expert_cache_misses], 0
    mov     byte [rel g_have_first], 0
    mov     byte [rel bench_pass], 1
    call    sys_clock_ns
    mov     [rel g_t0_ns], rax
    mov     byte [rel moe_enabled], 1
    call    ple_timing_reset
    call    moe_reset
    xor     edi, edi
    call    moe_begin
    jmp     .bp_run

.prefill_done:
    call    ple_timing_report_stderr
    call    sys_clock_ns
    sub     rax, [rel g_t0_ns]
    mov     r15, rax
    cmp     byte [rel moe_enabled], 0
    je      .timed
    call    moe_collect
    call    moe_end
.timed:
    mov     rax, r15
    cvtsi2sd xmm1, rax
    cvtsi2sd xmm2, r12
    mulsd   xmm2, [rel f64_1e9]
    divsd   xmm2, xmm1          ; prefill tok/s
    divsd   xmm1, [rel f64_1e6] ; TTFT ms
    sub     rsp, 16
    movsd   [rsp + 0], xmm2
    movsd   [rsp + 8], xmm1
    mov     edi, 1
    lea     rsi, [rel msg_prefill]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r12
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_prefill_u]
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp + 0]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_prefill_u2]
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp + 8]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_prefill_u3]
    call    write_cstr
    add     rsp, 16
    cmp     byte [rel moe_enabled], 0
    je      .stages_done
    call    print_read_stages
    lea     rsi, [rel msg_warm_parallel]
    call    print_parallel
.stages_done:
    cmp     byte [rel g_have_first], 0
    je      .start_decode
    lea     rsi, [rel msg_first]
    call    print_first_token

.start_decode:
    mov     r14, r12            ; the last prompt position has already been consumed
    cmp     byte [rel moe_enabled], 0
    je      .decode_clock
    call    moe_reset
%ifdef EXPERIMENTAL_DECODE_PAIR
    call    decode_pair_reset_routes
%endif
.decode_clock:
    call    sys_clock_ns
    mov     r15, rax            ; t0_ns
    xor     r13, r13            ; gen_count = 0

.dec_lp:
    cmp     r13, [rel g_n_tokens]
    jge     .print_perf
    cmp     qword [rel g_force_tokens], 0
    jne     .keep_writing
    cmp     ebx, Q4_TOK_IM_END
    je      .print_perf
    cmp     ebx, Q4_TOK_ENDOFTEXT
    je      .print_perf
    cmp     ebx, [rel g_cfg_eos]
    je      .print_perf
.keep_writing:

%ifdef EXPERT_LOOKAHEAD
    ; Text-mode scoring is offline and bounded by the same token buffer as replay.
    cmp     qword [rel g_n_tokens], ORACLE_MAX_TOKENS
    ja      .store_done
%else
    cmp     qword [rel g_oracle_mode], 0
    je      .store_done
%endif
    lea     rax, [rel g_oracle_toks]
    mov     [rax + r13 * 4], ebx
.store_done:
    mov     edi, ebx
    call    tok_write_stdout

    inc     r13
    cmp     r13, [rel g_n_tokens]
    jge     .print_perf

    mov     edi, MOE_WRITE
    call    moe_begin
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1              ; compute_logits = 1
    call    engine_forward_token
    mov     ebx, eax
    call    moe_collect
    call    moe_end
    inc     r14
    jmp     .dec_lp

.bench_mode:
    ; Warmup 1 token
    mov     edi, 1
    xor     esi, esi
    mov     edx, 1
    call    engine_forward_token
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
    call    engine_forward_token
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
%ifdef EXPERT_LOOKAHEAD
    cmp     qword [rel g_prompt_str], 0
    je      .skip_draft
    cmp     qword [rel g_bench_prefill], 0
    jne     .skip_draft
    cmp     qword [rel g_n_tokens], ORACLE_MAX_TOKENS
    ja      .skip_draft
    lea     rdi, [rel g_prompt_toks]
    mov     rsi, r12
    lea     rdx, [rel g_oracle_toks]
    mov     rcx, r13
    call    report_draft
.skip_draft:
%endif
    cmp     byte [rel moe_enabled], 0
    je      .after_write
    call    print_write_stages
.after_write:
%ifdef EXPERT_LOOKAHEAD
    call    print_ram_prefetch
    cmp     dword [rel cli_live_mode], 0
    je      .exit_ok
    call    print_generated_ids
%endif

.exit_ok:
    cmp     dword [rel g_expert_cache_mode], 0
    je      .do_exit
    mov     rbx, [rel g_expert_cache_hits]
    mov     r12, [rel g_expert_cache_misses]
    lea     r13, [rbx + r12]
    test    r13, r13
    jz      .do_exit
    mov     edi, 1
    lea     rsi, [rel msg_hits_hdr]
    call    write_cstr
    cvtsi2sd xmm0, rbx
    mulsd   xmm0, [rel f64_100]
    cvtsi2sd xmm1, r13
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_hits_pct]
    call    write_cstr
    mov     edi, 1
    mov     rsi, rbx
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_exp_slash]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r13
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_hits_comma]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r12
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_hits_tail]
    call    write_cstr
%ifdef EXPERIMENTAL_DECODE_PAIR
    mov     edi, 1
    lea     rsi, [rel msg_pair_hdr]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel pair_route_gpu0]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_pair_mid]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel pair_route_gpu1]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
%endif
.do_exit:
    cmp     qword [rel g_oracle_mode], 0
    je      .success
    call    cli_oracle_verify
    mov     edi, eax
    call    sys_exit_group
.success:
    xor     edi, edi
    call    sys_exit_group

.bad_input:
    mov     edi, 2
    lea     rsi, [rel msg_input]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.usage:
    mov     edi, 2
    lea     rsi, [rel msg_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

; Report the schedule actually run, including a silent serial fallback.
print_parallel:
    movzx   eax, byte [rel moe_parallel]
    jmp     print_labeled_number
print_first_token:
    mov     eax, [rel g_first_token]
print_labeled_number:
    push    rax
    mov     edi, 1
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rsp]
    call    write_u64
    pop     rax
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    jmp     write_cstr

; Warm-pass read account: drive, memory copy, card copy, math, card wait.
print_read_stages:
    push    rbx
    push    r12
    sub     rsp, 56
    xor     eax, eax
    mov     rcx, 5
    mov     rdi, rsp
    rep     stosq
    xor     ebx, ebx
.card:
    cmp     ebx, 2
    jge     .show
    imul    eax, ebx, 80
    lea     r12, [rel moe_reply]
    add     r12, rax
    xor     ecx, ecx
.field:
    cmp     ecx, 5
    jge     .next
    mov     rax, [r12 + rcx*8]
    add     [rsp + rcx*8], rax
    inc     ecx
    jmp     .field
.next:
    inc     ebx
    jmp     .card
.show:
    mov     edi, 1
    lea     rsi, [rel msg_stages]
    call    write_cstr
    xor     ebx, ebx
.num:
    cmp     ebx, 5
    jge     .nl
    test    ebx, ebx
    jz      .value
    mov     edi, 1
    lea     rsi, [rel msg_stage_sp]
    call    write_cstr
.value:
    mov     edi, 1
    mov     rsi, [rsp + rbx*8]
    call    write_u64
    inc     ebx
    jmp     .num
.nl:
    mov     edi, 1
    lea     rsi, [rel msg_stage_nl]
    call    write_cstr
    add     rsp, 56
    pop     r12
    pop     rbx
    ret

; Decode write account, one line per card: drive, memory copy, card copy, math, card wait.
print_write_stages:
    push    rbx
    push    r12
    xor     ebx, ebx
.card:
    cmp     ebx, 2
    jge     .done
    mov     edi, 1
    lea     rsi, [rel msg_write0]
    test    ebx, ebx
    jz      .label
    lea     rsi, [rel msg_write1]
.label:
    call    write_cstr
    mov     eax, ebx
    imul    eax, MoeCard_size
    lea     r12, [rel moe_reply + MOE_WRITE]
    add     r12, rax
    xor     ecx, ecx
.field:
    cmp     ecx, 5
    jge     .nl
    test    ecx, ecx
    jz      .value
    push    rcx
    mov     edi, 1
    lea     rsi, [rel msg_stage_sp]
    call    write_cstr
    pop     rcx
.value:
    push    rcx
    mov     edi, 1
    mov     rsi, [r12 + rcx*8]
    call    write_u64
    pop     rcx
    inc     ecx
    jmp     .field
.nl:
    push    rcx
    mov     edi, 1
    lea     rsi, [rel msg_stage_nl]
    call    write_cstr
    pop     rcx
    inc     ebx
    jmp     .card
.done:
    pop     r12
    pop     rbx
    ret

%ifdef EXPERT_LOOKAHEAD
print_ram_prefetch:
    mov     edi, 1
    lea     rsi, [rel msg_ram_decode]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ram_decode_prefetches]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_ram_prefill]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ram_prefill_prefetches]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_ram_hits]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ram_prefetch_hits]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_ram_wasted]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ram_prefetch_wasted]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    ret

; r13 = generated token count. Prints the serial Q4 IDs for exact-match scoring.
print_generated_ids:
    push    rbx
    push    r13
    mov     edi, 1
    lea     rsi, [rel msg_ids_hdr]
    call    write_cstr
    xor     ebx, ebx
.ids:
    cmp     rbx, [rsp]
    jge     .ids_done
    mov     edi, 1
    lea     rax, [rel g_oracle_toks]
    mov     esi, [rax + rbx * 4]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_sp]
    call    write_cstr
    inc     rbx
    jmp     .ids
.ids_done:
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    pop     r13
    pop     rbx
    ret
%endif

%ifdef EXPERT_LOOKAHEAD
; Restore a live prefix when asked, then consume the remaining prompt tokens.
; r12 = prompt length. Returns the first generated token.
cli_live_first:
    push    rbx
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    xor     r14d, r14d
    cmp     qword [rel g_restore_path], 0
    je      .prefill
    mov     rdi, [rel g_restore_path]
    mov     esi, [rel g_cached_depth]
    call    cli_restore_checkpoint
    test    eax, eax
    jnz     _start.bad_input
    mov     r14, [rel g_cached_depth]
.prefill:
    lea     r15, [r12 - 1]
.live_lp:
    cmp     r14, r15
    jge     .last
    mov     rax, r15
    sub     rax, r14
    mov     rbx, rax
    call    prefill_max_grant
    cmp     rbx, rax
    cmova   rbx, rax
    lea     rdi, [rel g_prompt_toks]
    lea     rdi, [rdi + r14 * 4]
    mov     esi, r14d
    mov     edx, ebx
    call    prefill_consume
    test    rax, rax
    jz      _start.bad_input
    add     r14, rax
    jmp     .live_lp
.last:
    lea     rax, [rel g_prompt_toks]
    mov     edi, [rax + r14 * 4]
    mov     esi, r14d
    mov     edx, 1
    call    engine_forward_token
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     rbx
    ret

cli_save_live_state:
    push    rdi
    sub     rsp, 8
    call    cli_decode_snapshot_path
    mov     rdi, rax
    mov     rsi, [rsp + 8]
    add     rsp, 8
    pop     rax
    jmp     cli_save_decode_state
%endif

; Shared by cold fill, warm fill and every replay. r12 = prompt length.
cli_bench_first:
    push    rbx
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    xor     r14d, r14d
    lea     r15, [r12 - 1]      ; batch_limit = N - 1
.bp_lp:
    cmp     r14, r15
    jge     .bp_last
    mov     rax, r15
    sub     rax, r14
    mov     rbx, rax
    call    prefill_max_grant
    cmp     rbx, rax
    cmova   rbx, rax
    lea     r13, [rel g_bp_chunk_toks]
    xor     r8d, r8d
    mov     r9d, 1000
.bp_fill:
    cmp     r8, rbx
    jge     .bp_call
    lea     eax, [r14d + r8d]
    xor     edx, edx
    div     r9d
    lea     eax, [edx + 100]
    mov     [r13 + r8 * 4], eax
    inc     r8
    jmp     .bp_fill
.bp_call:
    mov     rdi, r13
    mov     esi, r14d
    mov     edx, ebx
    call    prefill_consume
    test    rax, rax
    jz      _start.bad_input
    add     r14, rax
    jmp     .bp_lp

.bp_last:
    mov     eax, r14d
    xor     edx, edx
    mov     ecx, 1000
    div     ecx
    lea     edi, [edx + 100]
    mov     esi, r14d
    mov     edx, 1
    call    engine_forward_token
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     rbx
    ret

%include "cli_oracle.inc"
