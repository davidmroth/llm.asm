; CLI only. Keep token I/O, re-prefill, comparisons and diagnostics outside
; the timer. Both controls execute the same recorded, forced continuation.
%include "oracle_replay.inc"

section .rodata
%ifdef EXPERT_LOOKAHEAD
extern lookahead_begin, lookahead_finish, lookahead_staged, g_exp_bundle_bytes
extern lookahead_check_predictions
; Modes from expert_lookahead.h: record during warmup, then alternate
; ordinary decode and advance uploads. All passes use serial Q4 kernels.
oracle_widths: db 0, 1, 0, 1, 0
oracle_widths_end:
; 3 = serial reference, 4 = record grouped serial routes and predictions,
; 5 = grouped control, 6 = grouped with uploads. Reverse the second pair.
; Grouped verify stages up to nine rows, then runs the serial decode kernels.
grouped_passes: db 3, 4, 5, 6, 3, 6, 5, 3
grouped_passes_end:
; Same paired schedule and serial kernels, kept as the original exact flag.
exact_passes: db 3, 7, 8, 9, 3, 9, 8, 3
exact_passes_end:
oracle_label: db "Expert lookahead mode=",0
oracle_staged: db " staged_early=",0
%else
; Serial controls bracket a single-row check and 2/4/6/8 guesses + input.
oracle_widths: db 0, 1, 3, 5, 7, 9, 0
oracle_widths_end:
oracle_label: db "Oracle width=",0
%endif
oracle_inputs: db " inputs=",0
oracle_matches: db " matches=",0
oracle_rate: db " tok/s=",0
oracle_hits: db " hits=",0
oracle_loads: db " uploads=",0
oracle_bytes: db " bytes=",0
oracle_prefix: db " prefix=",0
oracle_wrong: db " mismatch_at=",0
oracle_got: db " predicted=",0
oracle_want: db " expected=",0
oracle_miss: db " miss=",0
oracle_warmup: db "Oracle warmup",10,0
oracle_failed: db "Oracle replay failed: prompt token changed or incomplete verification",10,0
%ifdef EXPERT_LOOKAHEAD
ram_decode_label: db "Decode RAM prefetch: ",0
ram_prefill_label: db " prefill=",0
ram_hits_label: db " hits=",0
ram_wasted_label: db " wasted=",0
%endif

section .bss
oracle_predictions: resd ORACLE_MAX_TOKENS

section .text
cli_oracle_verify:
    push    rbx
    push    r12
    push    r13
    lea     rsi, [rel oracle_warmup]
    mov     edi, 1
    call    write_cstr
%ifdef EXPERT_LOOKAHEAD
    mov     edi, 2
    cmp     qword [rel g_oracle_mode], 2
    jb      .warm
    mov     edi, 3
.warm:
%else
    xor     edi, edi
%endif
    call    cli_oracle_pass
    test    eax, eax
    jnz     .warm_failed
    lea     rbx, [rel oracle_widths]
    lea     r13, [rel oracle_widths_end]
%ifdef EXPERT_LOOKAHEAD
    cmp     qword [rel g_oracle_mode], 3
    jne     .check_grouped
    lea     rbx, [rel exact_passes]
    lea     r13, [rel exact_passes_end]
    jmp     .schedule_ready
.check_grouped:
    cmp     qword [rel g_oracle_mode], 2
    jne     .schedule_ready
    lea     rbx, [rel grouped_passes]
    lea     r13, [rel grouped_passes_end]
    ; The warmup already captured the serial control. Capture one batched
    ; trace before later passes overwrite it; synchronous dumps aren't timing.
    cmp     byte [rel g_layer_dump], 0
    je      .schedule_ready
    cmp     byte [rel g_force_batched_verify], 0
    je      .schedule_ready
    inc     rbx
    lea     r13, [rbx + 1]
.schedule_ready:
%endif
    xor     r12d, r12d
.pass:
    movzx   edi, byte [rbx]
    call    cli_oracle_pass
    or      r12d, eax
    test    eax, eax
    jz      .next
%ifdef EXPERT_LOOKAHEAD
    cmp     byte [rbx], 3
    je      .done
%endif
    cmp     byte [rbx], 0       ; never compare against a broken serial control
    je      .done
.next:
    inc     rbx
    cmp     rbx, r13
    jb      .pass
.done:
    mov     eax, r12d
    pop     r13
    pop     r12
    pop     rbx
    ret
.warm_failed:
    mov     r12d, 1
    jmp     .done

cli_oracle_pass:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
%ifdef EXPERT_LOOKAHEAD
    cmp     dword [rel cli_live_mode], 0
    je      .rebuild
    call    cli_decode_snapshot_path
    mov     rdi, rax
    mov     esi, [rel g_bench_prefill]
    call    cli_load_decode_state
    test    eax, eax
    jnz     .failed
    mov     eax, [rel g_first_token]
    jmp     .first_ready
.rebuild:
%endif
    call    engine_reset
    mov     r12, [rel g_bench_prefill]
    call    cli_bench_first
.first_ready:
    cmp     eax, [rel g_oracle_toks]
    jne     .failed
    call    moe_reset
    mov     qword [rel g_expert_cache_hits], 0
    mov     qword [rel g_expert_cache_misses], 0
    mov     edi, MOE_WRITE
    call    moe_begin
%ifdef EXPERT_LOOKAHEAD
    mov     edi, ebx
    mov     esi, [rel g_n_tokens]
    dec     esi
    call    lookahead_begin
    mov     r12d, eax
    ; Serial-dense verify still consumes one route per token, so the exact
    ; trace stays armed even when the grouped pass runs engine_prefill_chunk.
.keep_exact:
    cmp     byte [rel g_layer_dump], 0
    je      .origin_ready
    mov     edi, [rel g_bench_prefill]
    call    layer_dump_set_origin
.origin_ready:
%endif
    call    sys_clock_ns
    mov     r13, rax
    lea     rdi, [rel g_oracle_toks]
    mov     esi, [rel g_bench_prefill]
    mov     edx, [rel g_n_tokens]
    dec     edx
%ifdef EXPERT_LOOKAHEAD
    mov     ecx, r12d
%else
    mov     ecx, ebx
%endif
    lea     r8, [rel oracle_predictions]
    call    oracle_replay
    test    eax, eax
    jz      .failed
    mov     r12d, eax
%ifdef EXPERT_LOOKAHEAD
    call    lookahead_finish
%endif
    call    sys_clock_ns
    sub     rax, r13
    mov     r13, rax
    call    moe_collect
    call    moe_end
%ifdef EXPERT_LOOKAHEAD
    lea     rdi, [rel oracle_predictions]
    mov     esi, r12d
    call    lookahead_check_predictions
%endif
    call    cli_oracle_report
    jmp     .done
.failed:
    mov     edi, 2
    lea     rsi, [rel oracle_failed]
    call    write_cstr
    mov     eax, 1
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

%macro ORACLE_FIELD 2
    mov     edi, 1
    lea     rsi, [rel %1]
    call    write_cstr
    mov     edi, 1
    mov     rsi, %2
    call    write_u64
%endmacro

; ebx = width, r12 = timed inputs, r13 = elapsed ns
cli_oracle_report:
    push    r14
    push    r15
    sub     rsp, 8
    xor     r14d, r14d
    mov     r15, r12
    lea     rdi, [rel oracle_predictions]
    lea     rsi, [rel g_oracle_toks + 4]
    xor     ecx, ecx
.compare:
    mov     eax, [rdi + rcx*4]
    cmp     eax, [rsi + rcx*4]
    je      .match
    cmp     rcx, r15
    cmovb   r15, rcx
    jmp     .advance
.match:
    inc     r14d
.advance:
    inc     ecx
    cmp     ecx, r12d
    jb      .compare
    ORACLE_FIELD oracle_label, rbx
    ORACLE_FIELD oracle_inputs, r12
    ORACLE_FIELD oracle_matches, r14
    ORACLE_FIELD oracle_prefix, r15
    ORACLE_FIELD oracle_hits, [rel g_expert_cache_hits]
    ORACLE_FIELD oracle_loads, [rel g_expert_cache_misses]
%ifdef EXPERT_LOOKAHEAD
    ORACLE_FIELD oracle_staged, [rel lookahead_staged]
    ; Background DMA does not touch the main thread's MoE timers.
    mov     r14, [rel g_expert_cache_misses]
    imul    r14, [rel g_exp_bundle_bytes]
%else
    mov     r14, [rel moe_reply + MOE_WRITE + MoeCard.bytes]
    add     r14, [rel moe_reply + MOE_WRITE + MoeCard_size + MoeCard.bytes]
%endif
    ORACLE_FIELD oracle_bytes, r14
    mov     edi, 1
    lea     rsi, [rel oracle_rate]
    call    write_cstr
    cvtsi2sd xmm0, r12
    mulsd   xmm0, [rel f64_1e9]
    cvtsi2sd xmm1, r13
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    cmp     r15, r12
    je      .newline
    ORACLE_FIELD oracle_wrong, r15
    lea     rax, [rel oracle_predictions]
    mov     r14d, [rax + r15*4]
    ORACLE_FIELD oracle_got, r14
    lea     rax, [rel g_oracle_toks + 4]
    mov     r14d, [rax + r15*4]
    ORACLE_FIELD oracle_want, r14
    xor     ecx, ecx
.miss_lp:
    mov     [rsp], rcx
    lea     rdi, [rel oracle_predictions]
    lea     rsi, [rel g_oracle_toks + 4]
    mov     eax, [rdi + rcx*4]
    cmp     eax, [rsi + rcx*4]
    je      .miss_next
    mov     r14, rcx
    ORACLE_FIELD oracle_miss, r14
    mov     rcx, [rsp]
    lea     rax, [rel oracle_predictions]
    mov     r14d, [rax + rcx*4]
    ORACLE_FIELD oracle_got, r14
    mov     rcx, [rsp]
    lea     rax, [rel g_oracle_toks + 4]
    mov     r14d, [rax + rcx*4]
    ORACLE_FIELD oracle_want, r14
.miss_next:
    mov     rcx, [rsp]
    inc     ecx
    cmp     ecx, r12d
    jb      .miss_lp
.newline:
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
%ifdef EXPERT_LOOKAHEAD
    mov     edi, 1
    lea     rsi, [rel ram_decode_label]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ram_decode_prefetches]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel ram_prefill_label]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ram_prefill_prefetches]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel ram_hits_label]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ram_prefetch_hits]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel ram_wasted_label]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ram_prefetch_wasted]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
%endif
%ifndef EXPERT_LOOKAHEAD
    call    print_write_stages
%endif
    xor     eax, eax
    cmp     r15, r12
    setne   al
    add     rsp, 8
    pop     r15
    pop     r14
    ret
