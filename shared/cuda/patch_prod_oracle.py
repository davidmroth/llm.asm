#!/usr/bin/env python3
"""Apply the oracle-verify benchmark edits to a production Flash Next tree."""

from pathlib import Path
import sys


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if old not in text:
        raise SystemExit(f"{path}: pattern not found:\n{old[:180]}")
    path.write_text(text.replace(old, new, 1))


def main() -> None:
    root = Path(sys.argv[1])
    engine = root / "shared/cuda/engine.asm"
    decode = root / "shared/cuda/engine_decode.inc"
    cli = root / "shared/cuda/cli_main.asm"
    memory = root / "shared/cuda/memory_manager.asm"
    makefile = root / "06a-qwen3.8-flash-next-cuda/Makefile"

    replace_once(
        engine,
        "global engine_prefill_chunk\nglobal qwen4_prefill_chunk\n",
        "global engine_prefill_chunk\nglobal qwen4_prefill_chunk\n"
        "global engine_verify_chunk\nglobal engine_predict_head\nglobal engine_launch_head\n",
    )
    replace_once(
        engine,
        '%include "engine_decode.inc"\n%include "engine_prefill.inc"\n',
        '%include "engine_decode.inc"\n%include "engine_prefill.inc"\n%include "engine_verify.inc"\n',
    )
    replace_once(
        decode,
        """    ; 4. Final hyper_connection_mixer -> g_d_x [hidden]
    TAIL_SLAB sub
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

    TAIL_SLAB add
.rec_done:
""",
        """    call    engine_launch_head
.rec_done:
""",
    )

    replace_once(
        memory,
        """%macro ZERO_STATE 0
%ifdef ENGINE_WORKER
    mov     [rel reset_table + reset_count * 16], rdi
    mov     [rel reset_table + reset_count * 16 + 8], rsi
    %assign reset_count reset_count + 1
%endif
""",
        """%macro ZERO_STATE 0
    mov     [rel reset_table + reset_count * 16], rdi
    mov     [rel reset_table + reset_count * 16 + 8], rsi
    %assign reset_count reset_count + 1
""",
    )
    replace_once(
        memory,
        """%ifdef ENGINE_WORKER
section .bss
alignb 8
reset_table:    resq reset_count * 2
prefix_table:   resq prefix_count * 3
prefix_history: resq 2
""",
        """section .bss
alignb 8
reset_table:    resq reset_count * 2
%ifdef ENGINE_WORKER
prefix_table:   resq prefix_count * 3
prefix_history: resq 2
""",
    )
    text = memory.read_text()
    if "CLI reset for oracle replay" not in text:
        if not text.rstrip().endswith("%endif"):
            raise SystemExit("memory_manager.asm: expected trailing ENGINE_WORKER endif")
        text = text.rstrip() + """

; CLI reset for oracle replay. Worker builds keep the snapshot-aware reset above.
%ifndef ENGINE_WORKER
section .text
global engine_reset
global qwen4_reset
engine_reset:
qwen4_reset:
    push    rbx
    RESET_PLE_HISTORY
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
"""
        memory.write_text(text + "\n")

    replace_once(
        makefile,
        "$(BUILD)/engine.o: $(SHARED_CUDA)/engine.asm $(SHARED_CUDA)/prefill_profile.inc $(SHARED_CUDA)/engine_dispatch.inc $(SHARED_CUDA)/decode_pair.inc $(SHARED_CUDA)/engine_decode.inc $(SHARED_CUDA)/engine_prefill.inc $(ENGINE_HDRS) $(ENGINE_PTX) | $(BUILD)",
        "$(BUILD)/engine.o: $(SHARED_CUDA)/engine.asm $(SHARED_CUDA)/prefill_profile.inc $(SHARED_CUDA)/engine_dispatch.inc $(SHARED_CUDA)/decode_pair.inc $(SHARED_CUDA)/engine_decode.inc $(SHARED_CUDA)/engine_prefill.inc $(SHARED_CUDA)/engine_verify.inc $(ENGINE_HDRS) $(ENGINE_PTX) | $(BUILD)",
    )
    replace_once(
        makefile,
        """$(BUILD)/test_decode_pair: $(SHARED_CUDA)/test_decode_pair.c $(BUILD)/decode_pair.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack $^ -o $@
""",
        """$(BUILD)/test_decode_pair: $(SHARED_CUDA)/test_decode_pair.c $(BUILD)/decode_pair.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack $^ -o $@

$(BUILD)/test_oracle_verify: $(SHARED_CUDA)/test_oracle_verify.c $(SHARED_CUDA)/oracle_verify.c $(SHARED_CUDA)/oracle_verify.h | $(BUILD)
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -I$(SHARED_CUDA) $^ -o $@
""",
    )
    replace_once(
        makefile,
        "$(BUILD)/test_moe_worker $(BUILD)/test_decode_pair $(BUILD)/test_prefill",
        "$(BUILD)/test_moe_worker $(BUILD)/test_decode_pair $(BUILD)/test_oracle_verify $(BUILD)/test_prefill",
    )
    replace_once(
        makefile,
        "	$(BUILD)/test_decode_pair\n",
        "	$(BUILD)/test_decode_pair\n	$(BUILD)/test_oracle_verify\n",
    )

    patch_cli(cli)
    print("patched", root)


def patch_cli(cli: Path) -> None:
    replace_once(
        cli,
        "extern engine_forward_token\n%include \"prefill.inc\"\n",
        "extern engine_forward_token\nextern engine_reset\nextern engine_verify_chunk\n%include \"prefill.inc\"\n",
    )
    replace_once(
        cli,
        'db " [--raw] [--think] [--force-tokens] [-n <tokens>]", 10, 0',
        'db " [--raw] [--think] [--force-tokens] [--oracle-verify] [-n <tokens>]", 10, 0',
    )
    replace_once(
        cli,
        'flag_force:     db "--force-tokens", 0\n',
        'flag_force:     db "--force-tokens", 0\nflag_oracle:    db "--oracle-verify", 0\n',
    )
    replace_once(
        cli,
        'msg_hits_tail:  db " HtoD loads)", 10, 0\n',
        '''msg_hits_tail:  db " HtoD loads)", 10, 0
msg_oracle_hdr: db "Oracle ", 0
msg_oracle_mid: db " guesses: ", 0
msg_oracle_match: db " matches ", 0
msg_oracle_slash: db "/", 0
msg_oracle_speed: db " tok/s (", 0
msg_oracle_ms: db " ms)", 10, 0
''',
    )
    replace_once(
        cli,
        "g_force_tokens: resq 1\n",
        """g_force_tokens: resq 1
g_oracle_mode:  resq 1
g_oracle_saved: resq 1
g_oracle_toks:  resd 2048
g_oracle_pred:  resd 16
""",
    )
    replace_once(
        cli,
        """    lea     rsi, [rel flag_force]
    call    str_eq
    test    eax, eax
    jnz     .opt_force
""",
        """    lea     rsi, [rel flag_force]
    call    str_eq
    test    eax, eax
    jnz     .opt_force

    mov     rdi, rbx
    lea     rsi, [rel flag_oracle]
    call    str_eq
    test    eax, eax
    jnz     .opt_oracle
""",
    )
    replace_once(
        cli,
        """.opt_force:
    mov     qword [rel g_force_tokens], 1
    inc     r14
    jmp     .arg_lp
""",
        """.opt_force:
    mov     qword [rel g_force_tokens], 1
    inc     r14
    jmp     .arg_lp

.opt_oracle:
    mov     qword [rel g_oracle_mode], 1
    mov     qword [rel g_force_tokens], 1
    inc     r14
    jmp     .arg_lp
""",
    )
    replace_once(
        cli,
        """.keep_writing:

    mov     edi, ebx
    call    tok_write_stdout
""",
        """.keep_writing:

    cmp     qword [rel g_oracle_mode], 0
    je      .store_done
    cmp     r13, 2048
    jae     .bad_input
    lea     rax, [rel g_oracle_toks]
    mov     [rax + r13 * 4], ebx
.store_done:
    mov     edi, ebx
    call    tok_write_stdout
""",
    )
    replace_once(
        cli,
        """.print_perf:
    call    sys_clock_ns
""",
        """.print_perf:
    mov     [rel g_oracle_saved], r13
    call    sys_clock_ns
""",
    )
    replace_once(
        cli,
        """    lea     rsi, [rel msg_hits_tail]
    call    write_cstr
""",
        """    lea     rsi, [rel msg_hits_tail]
    call    write_cstr
    cmp     qword [rel g_oracle_mode], 0
    je      .skip_oracle
    call    cli_oracle_verify
.skip_oracle:
""",
    )
    cli.write_text(cli.read_text() + CLI_ORACLE_FUNCS)


CLI_ORACLE_FUNCS = r'''
; Rebuild the warm bench prompt and return the first token in ebx.
cli_oracle_prefill:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    call    engine_reset
    call    prefill_zero_recurrent
    mov     r12, [rel g_bench_prefill]
    xor     r14d, r14d
    lea     r15, [r12 - 1]
.pre_lp:
    cmp     r14, r15
    jge     .pre_last
    mov     rax, r15
    sub     rax, r14
    mov     rbx, rax
    call    prefill_max_grant
    cmp     rbx, rax
    cmova   rbx, rax
    lea     r13, [rel g_bp_chunk_toks]
    xor     r8d, r8d
    mov     r9d, 1000
.fill:
    cmp     r8, rbx
    jge     .consume
    lea     eax, [r14d + r8d]
    xor     edx, edx
    div     r9d
    lea     eax, [edx + 100]
    mov     [r13 + r8 * 4], eax
    inc     r8
    jmp     .fill
.consume:
    mov     rdi, r13
    mov     esi, r14d
    mov     edx, ebx
    call    prefill_consume
    test    rax, rax
    jz      .fail
    add     r14, rax
    jmp     .pre_lp
.pre_last:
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
    pop     r12
    pop     rbx
    mov     ebx, eax
    ret
.fail:
    mov     edi, 2
    lea     rsi, [rel msg_input]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

cli_oracle_group:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     [rsp + 16], edi
    call    cli_oracle_prefill
    cmp     ebx, [rel g_oracle_toks]
    jne     .mismatch_first
    mov     rax, [rel g_oracle_saved]
    dec     rax
    mov     [rsp + 0], rax
    mov     qword [rsp + 8], 0
    xor     r15d, r15d
    mov     r14, [rel g_bench_prefill]
    dec     r14
    call    moe_reset
    mov     qword [rel g_expert_cache_hits], 0
    mov     qword [rel g_expert_cache_misses], 0
    mov     edi, MOE_WRITE
    call    moe_begin
    call    sys_clock_ns
    mov     r13, rax
.chunk:
    mov     rax, [rsp + 0]
    test    rax, rax
    jz      .timed
    mov     ecx, [rsp + 16]
    cmp     rax, rcx
    cmovb   rcx, rax
    mov     ebp, ecx
    mov     rax, [rsp + 8]
    lea     rdi, [rel g_oracle_toks]
    lea     rdi, [rdi + rax * 4]
    mov     esi, r14d
    mov     edx, ebp
    lea     rcx, [rel g_oracle_pred]
    call    engine_verify_chunk
    test    eax, eax
    jz      .mismatch_first
    xor     ebx, ebx
.match:
    cmp     ebx, ebp
    jge     .advance
    mov     rax, [rsp + 8]
    add     rax, rbx
    inc     rax
    lea     rsi, [rel g_oracle_pred]
    mov     edx, [rsi + rbx * 4]
    lea     rsi, [rel g_oracle_toks]
    cmp     edx, [rsi + rax * 4]
    jne     .advance_one
    inc     r15d
.advance_one:
    inc     ebx
    jmp     .match
.advance:
    add     [rsp + 8], rbp
    sub     [rsp + 0], rbp
    add     r14d, ebp
    jmp     .chunk
.timed:
    call    sys_clock_ns
    sub     rax, r13
    mov     r12, rax
    call    moe_collect
    call    moe_end
    mov     edi, 1
    lea     rsi, [rel msg_oracle_hdr]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rsp + 16]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_oracle_mid]
    call    write_cstr
    cvtsi2sd xmm1, r12
    mov     rax, [rel g_oracle_saved]
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rel f64_1e9]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_oracle_speed]
    call    write_cstr
    cvtsi2sd xmm0, r12
    divsd   xmm0, [rel f64_1e6]
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_oracle_ms]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_oracle_match]
    call    write_cstr
    mov     edi, 1
    mov     esi, r15d
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_oracle_slash]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_oracle_saved]
    dec     rsi
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    mov     rbx, [rel g_expert_cache_hits]
    mov     r12, [rel g_expert_cache_misses]
    mov     edi, 1
    lea     rsi, [rel msg_hits_hdr]
    call    write_cstr
    mov     edi, 1
    mov     rsi, rbx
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
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.mismatch_first:
    mov     edi, 2
    lea     rsi, [rel msg_input]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

cli_oracle_verify:
    cmp     qword [rel g_bench_prefill], 0
    je      .done
    cmp     qword [rel g_oracle_saved], 2
    jb      .done
    mov     edi, 2
    call    cli_oracle_group
    mov     edi, 4
    call    cli_oracle_group
    mov     edi, 6
    call    cli_oracle_group
    mov     edi, 8
    call    cli_oracle_group
.done:
    ret
'''


if __name__ == "__main__":
    main()
