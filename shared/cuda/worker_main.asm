; ============================================================================
; worker_main.asm — Linux worker v4 (Q4W4). Framed binary stdin/stdout, no HTTP.
; Parameterized via model.inc (MODEL_VISION_HIDDEN, special token IDs).
; ============================================================================
bits 64
default rel
%include "constants.inc"
%include "model.inc"
%ifdef MOE_ACCOUNT
%include "moe_account.inc"
%include "model_format.inc"
%include "decode_timing.inc"
%include "prefill_timing.inc"
%include "gpu_math.inc"
extern prefill_timing_drained
extern g_expert_cache_mode, g_cfg_nlayers, g_cfg_nexp
section .rodata
moe_offer: db "ASM_MOE_V1=1", 0
evict_offer: db "ASM_MOE_EVICT_V1=1", 0
delta_offer: db "ASM_SNAP_DELTA_V1=1", 0
timing_offer: db "ASM_DECODE_TIMING_V1=1", 0
prefill_offer: db "ASM_PREFILL_TIMING_V1=1", 0
vision_offer: db "ASM_VISION_PARK_V1=1", 0
gpu_experts_offer: db "ASM_GPU_EXPERTS_ONLY=1", 0
%else
%include "decode_timing.inc"
%include "prefill_timing.inc"
%include "gpu_math.inc"
%endif

%define PROMPT_BYTES (4 * 1024 * 1024)
%ifndef MODEL_VISION_HIDDEN
    %define MODEL_VISION_HIDDEN 2048
%endif
%define MODEL_VISION_ROW_BYTES (MODEL_VISION_HIDDEN * 2)

extern g_cfg_hidden, g_vision_count, g_vision_grids, g_vision_rows
extern engine_prepare_positions
extern g_d_logits
extern engine_snapshot, engine_snapshot_delta, engine_snapshot_layout, cuda_htod, cuda_dtoh, g_prev_tok1
extern ple_timing_reset, ple_timing_report_stderr
extern g_ctx, g_cfg_eos, g_cfg_vocab, g_cfg_max_seq
extern engine_init, engine_reset, engine_prefix, engine_forward_token
%include "prefill.inc"
extern tok_encode_bpe, sys_write_all, sys_exit_group
extern expertCache_save
extern g_vision_dynamic, g_model_base
extern g_cpu_expert_off
extern vision_cache_bind, vision_cache_park_gpu1, vision_cache_restore_gpu1
extern vision_cache_is_parked
%include "prompt_bpe.inc"

%ifdef MODEL_DUAL_GPU
extern str_eq, g_dual_gpu
section .rodata
dual_flag: db "--dual-gpu", 0
%ifdef MODEL_Q2_GGUF
extern g_q2_path
q2_flag: db "--q2-gguf", 0
q2_long_flag: db "--q2-gguf-512k", 0
%endif
%endif
section .bss
word_buf: resd 1
limit: resd 1
text: resb PROMPT_BYTES
tokens: resd PROMPT_BYTES
saved_tokens: resd 524288
saved_len: resd 1
boundary: resd 1
discovery: resb 1
disk: resb 1
loading: resb 1
preserve: resb 1
trace_tokens: resb 1
%ifdef MOE_ACCOUNT
moe_requested: resb 1
evict_requested: resb 1
evict_enabled: resb 1
timing_requested: resb 1
timing_enabled: resb 1
timing_skipped: resb 1
prefill_requested: resb 1
prefill_enabled: resb 1
%endif
delta_requested: resb 1
delta_enabled: resb 1
vision_requested: resb 1
layout_buf: resb 2048
anchor: resd 1
sample_k: resd 1
candidates: resq 256

section .text
global _start
_start:
%ifdef MOE_ACCOUNT
    ; Negotiate before option parsing changes argc. Standalone replay clients
    ; keep the original handshake and receive no trailing bytes.
    mov     rax, [rsp]
    lea     rbx, [rsp + rax*8 + 16]
.environment:
    mov     rdi, [rbx]
    test    rdi, rdi
    jz      .options
    add     rbx, 8
    mov     r12, rdi
    lea     rsi, [rel moe_offer]
    call    str_eq
    test    eax, eax
    jz      .check_evict_offer
    mov     byte [moe_requested], 1
    jmp     .environment
.check_evict_offer:
    mov     rdi, r12
    lea     rsi, [rel evict_offer]
    call    str_eq
    test    eax, eax
    jz      .check_delta_offer
    mov     byte [evict_requested], 1
    jmp     .environment
.check_delta_offer:
    mov     rdi, r12
    lea     rsi, [rel delta_offer]
    call    str_eq
    test    eax, eax
    jz      .check_timing_offer
    mov     byte [delta_requested], 1
    jmp     .environment
.check_timing_offer:
    mov     rdi, r12
    lea     rsi, [rel timing_offer]
    call    str_eq
    test    eax, eax
    jz      .check_prefill_offer
    mov     byte [timing_requested], 1
    jmp     .environment
.check_prefill_offer:
    mov     rdi, r12
    lea     rsi, [rel prefill_offer]
    call    str_eq
    test    eax, eax
    jz      .check_vision_offer
    mov     byte [prefill_requested], 1
    jmp     .environment
.check_vision_offer:
    mov     rdi, r12
    lea     rsi, [rel vision_offer]
    call    str_eq
    test    eax, eax
    jz      .check_gpu_experts_offer
    mov     byte [vision_requested], 1
    jmp     .environment
.check_gpu_experts_offer:
    mov     rdi, r12
    lea     rsi, [rel gpu_experts_offer]
    call    str_eq
    test    eax, eax
    jz      .environment
    mov     byte [rel g_cpu_expert_off], 1
    jmp     .environment
.options:
%endif
%ifdef MODEL_Q2_GGUF
    mov     r15d, Q2_NATIVE_CTX
    mov     rax, [rsp]
    cmp     rax, 5
    jb      .check_dual
    mov     rdi, [rsp + rax*8 - 8]
    lea     rsi, [rel q2_flag]
    call    str_eq
    test    eax, eax
    jnz     .q2
    mov     rax, [rsp]
    mov     rdi, [rsp + rax*8 - 8]
    lea     rsi, [rel q2_long_flag]
    call    str_eq
    test    eax, eax
    jz      .check_dual
    mov     r15d, Q2_EXTENDED_CTX
.q2:
    mov     rax, [rsp]
    mov     rax, [rsp + rax*8]
    mov     [rel g_q2_path], rax
    mov     byte [rel g_dual_gpu], 1
    sub     qword [rsp], 2
    jmp     .protocol
.check_dual:
%endif
%ifdef MODEL_DUAL_GPU
    cmp     qword [rsp], 4
    jb      .protocol
    mov     rax, [rsp]
    mov     rdi, [rsp + rax*8]
    lea     rsi, [rel dual_flag]
    call    str_eq
    test    eax, eax
    jz      .protocol
    mov     byte [rel g_dual_gpu], 1
    dec     qword [rsp]
.protocol:
%endif
    cmp     qword [rsp], 4
    jne     .normal
    mov     rax, [rsp+32]
    cmp     dword [rax], 'Q4S3'
    jne     .check_discovery
    mov     byte [disk], 1
    jmp     .discover
.check_discovery:
    cmp     dword [rax], 'Q4D3'
    jne     fail
.discover:
    mov     byte [discovery], 1
    jmp     .init
.normal:
    cmp     qword [rsp], 3
    jne     fail
.init:
    mov     rdi, [rsp+16]
    mov     rsi, [rsp+24]
    mov     edx, 524288
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel g_q2_path], 0
    je      .init_ctx
    mov     edx, r15d
.init_ctx:
%endif
%ifdef MODEL_DUAL_GPU
    cmp     byte [vision_requested], 1
    jne     .engine
    cmp     byte [rel g_dual_gpu], 1
    jne     .engine
    mov     byte [rel g_vision_dynamic], 1
.engine:
%endif
    call    engine_init
    mov     rdi, [rel g_model_base]
    call    vision_cache_bind
    mov     eax, 'Q4W4'
    cmp     byte [discovery], 0
    je      .version
    mov     eax, 'Q4D3'
    cmp     byte [disk], 0
    je      .version
    mov     eax, 'Q4S3'
.version:
    call    send_word
    mov     eax, [g_cfg_max_seq]
%ifdef MOE_ACCOUNT
    ; Do not insert timing events into graph capture during engine_init.
    cmp     byte [moe_requested], 1
    jne     .context
    cmp     byte [g_dual_gpu], 1
    jne     .context
    cmp     dword [g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .context
    cmp     dword [g_cfg_nlayers], 48
    jne     .context
    cmp     dword [g_cfg_nexp], 512
    jne     .context
    mov     byte [moe_enabled], 1
    bts     eax, 31
%ifndef EXPERIMENTAL_DECODE_PAIR
    ; Paired decode interleaves both cards, which one timeline cannot split.
    cmp     byte [timing_requested], 1
    jne     .check_evict
    mov     byte [timing_enabled], 1
    bts     eax, 28
    mov     ebx, eax
    call    decode_timing_enable
    ; Prefill timing shares the skip bit and follows the DEC1 trailer.
    cmp     byte [prefill_requested], 1
    jne     .timing_ready
    mov     byte [prefill_enabled], 1
    bts     ebx, 27
    lea     rdi, [rel moe_reply]
    call    prefill_timing_enable
    lea     rax, [rel prefill_timing_drained]
    mov     [rel moe_fence_listeners], rax
.timing_ready:
    mov     eax, ebx
.check_evict:
%endif
    cmp     byte [evict_requested], 1
    jne     .context
    mov     byte [evict_enabled], 1
    bts     eax, 30
.context:
%endif
    cmp     byte [disk], 1
    jne     .vision_capability
    cmp     byte [delta_requested], 1
    jne     .vision_capability
    mov     byte [delta_enabled], 1
    bts     eax, 29
.vision_capability:
    cmp     byte [rel g_vision_dynamic], 1
    jne     .send_context
    bts     eax, 26
.send_context:
    call    send_word
.request:
    mov     dword [g_vision_count], 0
    call    read_word
    cmp     eax, 0xfffffff9
    je      .vision_park
    cmp     eax, 0xfffffff8
    je      .vision_restore
    call    vision_cache_is_parked
    test    eax, eax
    jnz     .reject
    mov     eax, [word_buf]
    mov     [limit], eax
    xor     r12d, r12d
    xor     r15d, r15d
.segment:
    call    read_word
    test    eax, eax
    jz      .encoded
    js      .control
    add     r15, rax
    cmp     r15, PROMPT_BYTES
    ja      fail
    mov     ebx, eax
    mov     edx, eax
    lea     rsi, [text]
    call    read_exact
    lea     rdi, [text]
    mov     esi, ebx
    lea     rdx, [tokens + r12*4]
    mov     ecx, ebx
    call    encode_prompt
    add     r12, rax
    jmp     .segment
.control:
    inc     r15
    cmp     r15, PROMPT_BYTES
    ja      fail
    and     eax, 0x7fffffff
    cmp     eax, [g_cfg_vocab]
    jae     fail
    mov     [tokens + r12*4], eax
    inc     r12
    jmp     .segment
.encoded:
    ; Limit bit 30 extends the terminated segment stream with image data.
    btr     dword [limit], 30
    jnc     .check_preserve
    call    read_images
    ; Token IDs alone cannot identify an image for prefix reuse.
    bts     dword [limit], 31
.check_preserve:
    ; Limit bit 29 reuses the saved prefix checkpoint without overwriting it
    ; (used for ephemeral tool-call correction passes).
    btr     dword [limit], 29
    setc    byte [preserve]
    ; Limit bit 28 enables opt-in selected-token-ID tracing frames (-4, id).
    btr     dword [limit], 28
    setc    byte [trace_tokens]
%ifdef MOE_ACCOUNT
    ; Limit bit 27 skips timing for one reply, so benchmarks can interleave
    ; timed and untimed replies in one process.
    cmp     byte [timing_enabled], 0
    je      .check_length
    btr     dword [limit], 27
    setc    byte [timing_skipped]
%endif
.check_length:
    test    r12, r12
    jz      .reject
    mov     eax, [limit]
    and     eax, 0x7fffffff
    add     rax, r12
    mov     ecx, [g_cfg_max_seq]
    cmp     rax, rcx
    ja      .reject
    mov     edi, eax
    call    engine_prepare_positions
    test    eax, eax
    jnz     fail
    mov     eax, r12d
    call    send_word
    ; Leave a small, mutable generation suffix and align to complete
    ; attention groups. Never restore a partial recurrent checkpoint.
    xor     eax, eax
    btr     dword [limit], 31
    jc      .boundary
    cmp     r12, 264
    jb      .boundary
    lea     eax, [r12-8]
    and     eax, -256
.boundary:
    mov     [boundary], eax
    mov     r14d, [saved_len]
    test    r14, r14
    jz      .miss
    cmp     r14d, eax
    ja      .miss
    mov     rcx, r14
    lea     rsi, [tokens]
    lea     rdi, [saved_tokens]
    repe cmpsd
    jne     .miss
    mov     edi, 1
    call    engine_prefix
    jmp     .ready
.miss:
    xor     r14d, r14d
    mov     [saved_len], r14d
    call    engine_reset
.ready:
    mov     eax, r14d
    call    send_word
    cmp     byte [discovery], 0
    je      .generate
    mov     edi, 1
    lea     rsi, [tokens]
    lea     rdx, [r12*4]
    call    sys_write_all
    test    rax, rax
    jnz     fail
.generate:
    cmp     byte [disk], 0
    je      .begin
    call    read_word
    mov     [anchor], eax
    call    read_word
    test    eax, eax
    jz      .begin
    cmp     eax, [boundary]
    ja      fail
    test    al, al
    jnz     fail
    test    r14, r14
    jnz     fail
    mov     r14d, eax
    mov     byte [loading], 1
    call    snapshot
    mov     byte [loading], 0
    xor     edi, edi
    call    engine_prefix
    mov     rcx, r14
    lea     rsi, [tokens]
    lea     rdi, [saved_tokens]
    rep movsd
    mov     [saved_len], r14d
.begin:
    cmp     byte [preserve], 0
    je      .begin_prefill
    mov     dword [boundary], 0
.begin_prefill:
    mov     edi, r12d
    call    engine_fit_prefill_chunk
    call    ple_timing_reset
%ifdef MOE_ACCOUNT
    call    moe_reset
    movzx   edi, byte [timing_skipped]
    call    decode_timing_reset
    movzx   edi, byte [timing_skipped]
    call    prefill_timing_reset
%endif
    dec     r12
    mov     ebx, [tokens + r12*4]
.step:
    ; The client grants one chunk or token at a time. Zero cancels.
    ; High bit (0x80000000 | id) forces token id during decode.
    call    read_word
    DT_ENTER DT_OTHER
    test    eax, eax
    jz      .complete
    js      .force
    dec     eax
    cmp     eax, 256
    ja      .reject_grant
    cmp     eax, [g_cfg_vocab]
    ja      .reject_grant
    mov     [sample_k], eax
    cmp     r14, r12
    jae     .decode
    mov     r13, r12
    sub     r13, r14
    mov     eax, [boundary]
    sub     rax, r14
    jbe     .prefill
    cmp     r13, rax
    cmova   r13, rax
    mov     eax, [anchor]
    sub     rax, r14
    jbe     .prefill
    cmp     r13, rax
    cmova   r13, rax
.prefill:
%ifdef MOE_ACCOUNT
    mov     edi, MOE_READ
    call    moe_begin
    GM_ALWAYS gpu_math_begin_prefill
    DT_HOOK prefill_enabled, prefill_timing_begin_grant, {[rel pf_installed]}
%endif
    lea     rdi, [tokens + r14*4]
    mov     esi, r14d
    mov     edx, r13d
    ; The grant ends at the next checkpoint. Prefill chooses the schedule.
    call    prefill_consume
    test    eax, eax
    jz      fail
    mov     r13d, eax
%ifdef MOE_ACCOUNT
    DT_HOOK prefill_timing_active, prefill_timing_end_grant, r13d
    PM_ARGS gpu_math_end_prefill, r13d
    call    moe_end
%endif
    add     r14, r13
    cmp     byte [disk], 0
    je      .check_save
    cmp     r14d, [anchor]
    je      .export
    cmp     r14d, [boundary]
    jne     .check_save
.export:
    mov     eax, -2
    call    send_word
    mov     eax, r14d
    call    send_word
    cmp     byte [delta_enabled], 0
    je      .export_full
    call    read_word
    mov     r13d, eax
    cmp     r13d, r14d
    jae     fail
    test    r13b, 255
    jnz     fail
    mov     edi, r14d
    mov     esi, r13d
    lea     rdx, [layout_buf]
    call    engine_snapshot_layout
    mov     edx, eax
    mov     edi, 1
    lea     rsi, [layout_buf]
    call    sys_write_all
    test    rax, rax
    jnz     fail
    mov     edi, r14d
    mov     esi, r13d
    call    snapshot_delta
    jmp     .check_save
.export_full:
    call    snapshot
.check_save:
    cmp     r14d, [boundary]
    jne     .progress
    xor     edi, edi
    call    engine_prefix
    mov     rcx, r14
    lea     rsi, [tokens]
    lea     rdi, [saved_tokens]
    rep movsd
    mov     [saved_len], r14d
.progress:
    cmp     r14, r12
    jae     .ready_write
    mov     eax, -1
    call    send_word
    jmp     .step
.ready_write:
    ; Prompt is fully read. Decode grants and forced tokens are now legal.
    mov     eax, -5
    call    send_word
    jmp     .step
.force:
    cmp     r14, r12
    jb      .reject_grant
    and     eax, 0x7fffffff
    cmp     eax, [g_cfg_vocab]
    jae     .reject_grant
    cmp     dword [limit], 0
    je      .reject_grant
    dec     dword [limit]
    mov     r13d, eax
    xor     edx, edx
    jmp     .forward
.decode:
    cmp     dword [limit], 0
    je      .reject_grant
    dec     dword [limit]
    mov     edx, 1
.forward:
    ; The lease starts after prefill, which may still use the borrowed scratch.
    GM_ALWAYS gpu_math_begin_reply
    mov     r15d, edx
%ifdef MOE_ACCOUNT
    mov     edi, MOE_WRITE
    call    moe_begin
%endif
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, r15d
%ifdef MOE_ACCOUNT
    DT_HOOK timing_enabled, decode_timing_begin_token, {[rel pf_installed]}
%endif
    call    engine_forward_token
    DT_CALL decode_timing_end_token
%ifdef MOE_ACCOUNT
    mov     [word_buf], eax
    call    moe_collect
    call    moe_end
    mov     eax, [word_buf]
%endif
    inc     r14
    test    r15d, r15d
    cmovz   eax, r13d
    jz      .selected
    cmp     dword [sample_k], 0
    je      .selected
    DT_ENTER DT_SELECT
    call    sample_token
.selected:
    DT_ENTER DT_OTHER
    cmp     eax, Q4_TOK_ENDOFTEXT
    je      .stop
    cmp     eax, Q4_TOK_IM_END
    je      .stop
    cmp     eax, [g_cfg_eos]
    je      .stop
    cmp     eax, [g_cfg_vocab]
    jae     fail
    mov     ebx, eax
    DT_ENTER DT_API
    cmp     byte [trace_tokens], 0
    je      .emit_bytes
    mov     eax, -4
    call    send_word
    mov     eax, ebx
    call    send_word
.emit_bytes:
    mov     rcx, [g_ctx + CTX_TOK_OFFS_PTR]
    mov     r13d, [rcx + rbx*4]
    mov     eax, [rcx + rbx*4 + 4]
    sub     eax, r13d
    mov     r15d, eax
    inc     eax
    call    send_word
    mov     edi, 1
    mov     rsi, [g_ctx + CTX_TOK_BYTES_PTR]
    add     rsi, r13
    mov     rdx, r15
    call    sys_write_all
    test    rax, rax
    jnz     fail
    jmp     .step
.stop:
    xor     eax, eax
    call    send_word
    jmp     .complete
.reject_grant:
    ; A grant that is illegal for this phase ends the request only.
    mov     eax, -6
    call    send_word
.complete:
    GM_ALWAYS gpu_math_end_reply
%ifdef MOE_ACCOUNT
    cmp     byte [timing_enabled], 0
    je      .timed
    call    decode_timing_finish
    mov     r13, rax
.timed:
%endif
    call    ple_timing_report_stderr
    call    expertCache_save
%ifdef MOE_ACCOUNT
    cmp     byte [moe_enabled], 0
    je      .request
    ; Sent first because an invalid MOE1 account omits the trailers after it.
    cmp     byte [timing_enabled], 0
    je      .send_moe
    mov     eax, 'DEC1'
    call    send_word
    mov     eax, DT_BYTES
    call    send_word
    mov     edi, 1
    mov     rsi, r13
    mov     edx, DT_BYTES
    call    sys_write_all
    test    rax, rax
    jnz     fail
    cmp     byte [prefill_enabled], 0
    je      .send_moe
    mov     eax, 'PRE1'
    call    send_word
    mov     eax, PT_BYTES
    call    send_word
    call    prefill_timing_finish
    mov     edi, 1
    mov     rsi, rax
    mov     edx, PT_BYTES
    call    sys_write_all
    test    rax, rax
    jnz     fail
.send_moe:
    mov     eax, 'MOE1'
    call    send_word
    cmp     byte [moe_invalid], 0
    jne     .reject
    mov     eax, MOE_BYTES
    call    send_word
    mov     edi, 1
    lea     rsi, [moe_reply]
    mov     edx, MOE_BYTES
    call    sys_write_all
    test    rax, rax
    jnz     fail
    cmp     byte [evict_enabled], 0
    je      .request
    mov     eax, 'EVC1'
    call    send_word
    cmp     byte [moe_invalid], 0
    jne     .reject
    mov     eax, MOE_EVICT_BYTES
    call    send_word
    mov     edi, 1
    lea     rsi, [moe_evictions]
    mov     edx, MOE_EVICT_BYTES
    call    sys_write_all
    test    rax, rax
    jnz     fail
%endif
    jmp     .request
.vision_park:
    call    vision_cache_park_gpu1
    call    send_word
    jmp     .request
.vision_restore:
    call    vision_cache_restore_gpu1
    call    send_word
    jmp     .request
.reject:
    xor     eax, eax
    call    send_word
    call    expertCache_save
    jmp     .request

; The prompt text buffer is dead during decode. Keep the top K ordered
; by descending logit, breaking ties by ascending vocabulary index.
sample_token:
    sub     rsp, 8
    mov     edx, [g_cfg_vocab]
    cmp     edx, PROMPT_BYTES / 4
    ja      fail
    shl     edx, 2
    lea     rdi, [text]
    mov     rsi, [g_d_logits]
    call    cuda_dtoh
    lea     rdi, [candidates]
    lea     rsi, [text]
    mov     r8d, [sample_k]
    xor     ecx, ecx
    xor     edx, edx
.next:
    movss   xmm0, [rsi+rcx*4]
    cmp     edx, r8d
    jb      .grow
    ucomiss xmm0, [rdi+rdx*8-8]
    jbe     .skip
    lea     eax, [rdx-1]
    jmp     .insert
.grow:
    mov     eax, edx
    inc     edx
.insert:
    test    eax, eax
    jz      .store
    ucomiss xmm0, [rdi+rax*8-8]
    jbe     .store
    mov     r9, [rdi+rax*8-8]
    mov     [rdi+rax*8], r9
    dec     eax
    jmp     .insert
.store:
    movss   [rdi+rax*8], xmm0
    mov     [rdi+rax*8+4], ecx
.skip:
    inc     ecx
    cmp     ecx, [g_cfg_vocab]
    jb      .next
    DT_ENTER DT_API
    mov     eax, -3
    call    send_word
    mov     edi, 1
    lea     rsi, [candidates]
    mov     edx, [sample_k]
    shl     edx, 3
    call    sys_write_all
    test    rax, rax
    jnz     fail
    call    read_word
    cmp     eax, [sample_k]
    jae     fail
    lea     rcx, [candidates]
    mov     eax, [rcx+rax*8+4]
    add     rsp, 8
    ret

; Vision markers arrive as control segments, never by interpreting user text.
; Validate the exact token spans before consuming each packed FP16 matrix.
read_images:
    cmp     dword [g_cfg_hidden], MODEL_VISION_HIDDEN
    jne     fail
    call    read_word
    test    eax, eax
    jz      fail
    cmp     eax, 8
    ja      fail
    mov     [g_vision_count], eax
    mov     ebx, eax
    lea     r13, [g_vision_grids]
    xor     r14d, r14d
    xor     r15d, r15d
.scan:
    cmp     r14, r12
    jae     .done
    mov     eax, [tokens + r14*4]
    inc     r14
    cmp     eax, IMAGE_PAD
    je      fail
    cmp     eax, VISION_END
    je      fail
    cmp     eax, VISION_START
    jne     .scan
    sub     ebx, 1
    jc      fail
    mov     [r13], r14d
    call    read_word
    mov     [r13+4], eax
    call    read_word
    mov     [r13+8], eax
    mul     dword [r13+4]
    test    edx, edx
    jnz     fail
    test    eax, eax
    jz      fail
    lea     rcx, [r15+rax]
    cmp     rcx, 16384
    ja      fail
    lea     rcx, [r14+rax]
    cmp     rcx, r12
    jae     fail
.pads:
    cmp     dword [tokens + r14*4], IMAGE_PAD
    jne     fail
    inc     r14
    cmp     r14, rcx
    jb      .pads
    cmp     dword [tokens + r14*4], VISION_END
    jne     fail
    inc     r14
    mov     rsi, r15
    add     r15, rax
%if (MODEL_VISION_ROW_BYTES & (MODEL_VISION_ROW_BYTES - 1)) == 0
    shl     rsi, __?ilog2e?__(MODEL_VISION_ROW_BYTES)
%else
    imul    rsi, MODEL_VISION_ROW_BYTES
%endif
    lea     rsi, [g_vision_rows + rsi]
    mov     edx, eax
%if (MODEL_VISION_ROW_BYTES & (MODEL_VISION_ROW_BYTES - 1)) == 0
    shl     edx, __?ilog2e?__(MODEL_VISION_ROW_BYTES)
%else
    imul    edx, MODEL_VISION_ROW_BYTES
%endif
    mov     r8, rsi
    call    read_exact
    ; Reject NaNs and infinities before the rows reach model arithmetic.
.finite:
    movzx   eax, word [r8]
    and     eax, 0x7c00
    cmp     eax, 0x7c00
    je      fail
    add     r8, 2
    cmp     r8, rsi
    jb      .finite
    add     r13, 12
    jmp     .scan
.done:
    test    ebx, ebx
    jnz     fail
    ret

snapshot:
    mov     edi, r14d
    xor     esi, esi
snapshot_delta:
    sub     rsp, 8
    call    engine_snapshot_delta
    lea     rdi, [g_prev_tok1]
    mov     esi, 16
    call    snapshot_bytes
    xor     eax, eax
    call    send_word
    add     rsp, 8
    ret

global snapshot_region
snapshot_region:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
.next:
    test    r12, r12
    jz      .done
    mov     r13d, PROMPT_BYTES
    cmp     r12, r13
    cmovb   r13, r12
    cmp     byte [loading], 0
    jne     .load
    lea     rdi, [text]
    mov     rsi, rbx
    mov     rdx, r13
    call    cuda_dtoh
    lea     rdi, [text]
    mov     rsi, r13
    call    snapshot_bytes
    jmp     .advance
.load:
    lea     rdi, [text]
    mov     rsi, r13
    call    snapshot_bytes
    mov     rdi, rbx
    lea     rsi, [text]
    mov     rdx, r13
    call    cuda_htod
.advance:
    add     rbx, r13
    sub     r12, r13
    jmp     .next
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

snapshot_bytes:
    push    rdi
    push    rsi
    sub     rsp, 8
    mov     eax, esi
    call    send_word
    mov     rdx, [rsp+8]
    mov     rsi, [rsp+16]
    cmp     byte [loading], 0
    jne     .read
    mov     edi, 1
    call    sys_write_all
    test    rax, rax
    jnz     fail
    jmp     .done
.read:
    call    read_exact
.done:
    add     rsp, 24
    ret

send_word:
    mov     [word_buf], eax
    mov     edi, 1
    lea     rsi, [word_buf]
    mov     edx, 4
    sub     rsp, 8
    call    sys_write_all
    add     rsp, 8
    test    rax, rax
    jnz     fail
    ret

read_word:
    lea     rsi, [word_buf]
    mov     edx, 4
    call    read_exact
    mov     eax, [word_buf]
    ret
read_exact:
    xor     edi, edi
    mov     eax, SYS_read
    syscall
    cmp     rax, -4
    je      read_exact
    test    rax, rax
    js      fail
    jz      closed
    add     rsi, rax
    sub     rdx, rax
    jnz     read_exact
    ret
closed:
    call    expertCache_save
    xor     edi, edi
    jmp     sys_exit_group
fail:
    call    expertCache_save
    mov     edi, 1
    jmp     sys_exit_group
