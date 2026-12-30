; ============================================================================
; engine_verify.inc — Per-position Q4 predictions after a small prefill chunk
; Included inside shared/cuda/engine.asm (.text section).
; ============================================================================

extern cuMemcpyDtoDAsync_v2

; ----------------------------------------------------------------------------
; void engine_launch_head(void)
; Runs the final mixer, lm_head and argmax from the current g_d_h residual.
; Does not download the token, so CUDA Graph capture can record it.
; ----------------------------------------------------------------------------
global engine_launch_head
engine_launch_head:
    ; Call entry is 8-byte aligned. Saving r13 restores 16-byte SysV alignment
    ; for the nested mixer, GEMV and CUDA launches.
    push    r13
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

    mov     rdi, [rel g_off_lm_wq]
    mov     rsi, [rel g_off_lm_ws]
    mov     rdx, [rel g_d_x]
    mov     rcx, [rel g_d_logits]
    mov     r8d, [rel g_cfg_vocab]
    mov     r9d, [rel g_cfg_hidden]
    call    run_gemv_q4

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
    pop     r13
    ret

; ----------------------------------------------------------------------------
; uint32 engine_predict_head(void)
; Launches the output head and returns the greedy token.
; ----------------------------------------------------------------------------
global engine_predict_head
engine_predict_head:
    sub     rsp, 8
    call    engine_launch_head
    lea     rdi, [rel g_out_tok_host]
    mov     rsi, [rel g_d_out_tok]
    mov     edx, 4
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    mov     eax, [rel g_out_tok_host]
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void engine_copy_prefill_row(uint32 row)
; Copies one prefill residual row into the decode residual buffer.
; ----------------------------------------------------------------------------
engine_copy_prefill_row:
    ; Call entry is 8-byte aligned. Saving rbx restores 16-byte SysV alignment.
    push    rbx
    mov     ebx, edi
    mov     eax, [rel g_cfg_hc_d]
    shl     rax, 2
    mov     rdx, rax
    imul    rbx, rax
    mov     rdi, [rel g_d_h]
    mov     rsi, [rel g_d_pf_h]
    add     rsi, rbx
    mov     rcx, [rel g_stream]
    call    cuMemcpyDtoDAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel verify_copy_label]
    call    cuda_check_or_die
    pop     rbx
    ret

%ifdef EXPERT_LOOKAHEAD
extern lookahead_exact

; Q4 keeps decode state in GPU 0's address space on both devices. Bind
; the original GPU 0 rows even after prefill scratch pointers have swapped.
exact_bind_row:
    mov     eax, [rel g_cfg_hc_d]
    imul    rax, rsi
    mov     rcx, [rdi]
    lea     rax, [rcx + rax*4]
    mov     [rel g_d_h], rax
    mov     eax, [rel g_cfg_hidden]
    imul    rax, rsi
    mov     rcx, [rdi + 8]
    lea     rax, [rcx + rax*4]
    mov     [rel g_d_ple_emb], rax
    mov     rcx, [rdi + 16]
    lea     rax, [rcx + rsi*4]
    mov     [rel g_d_pos], rax
    ret

; Stage chronological inputs once. Grouped and exact verification both
; run the ordinary serial decode kernels so Q4 tokens match one-at-a-time
; decode. The unused prefill projection buffer holds device positions.
exact_verify_layers:
    push    qword [rel g_d_pos]
    push    qword [rel g_d_ple_emb]
    push    qword [rel g_d_h]
    sub     rsp, 64                 ; 3 pointers + up to nine u32 positions
    mov     [rel g_pf_B], edx
    mov     [rel g_pf_start_pos], esi
    call    prefill_stage_inputs
    mov     rax, [rel g_d_pf_h]
    mov     [rsp], rax
    mov     rax, [rel g_d_pf_ple_emb]
    mov     [rsp + 8], rax
    mov     rdi, [rel g_d_pf_x]
    mov     [rsp + 16], rdi
    mov     eax, [rel g_pf_start_pos]
    xor     edx, edx
.position:
    mov     [rsp + 24 + rdx*4], eax
    inc     eax
    inc     edx
    cmp     edx, [rel g_pf_B]
    jb      .position
    lea     rsi, [rsp + 24]
    shl     edx, 2
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
    xor     edi, edi
    mov     rsi, rsp
    call    record_exact_pass
    add     rsp, 64
    pop     qword [rel g_d_h]
    pop     qword [rel g_d_ple_emb]
    pop     qword [rel g_d_pos]
    ret
%endif

; ----------------------------------------------------------------------------
; uint32 engine_verify_chunk(uint32 *toks, uint32 start, uint32 count, uint32 *out)
; Consumes count tokens as one prefill chunk and writes a greedy prediction
; for every position. Returns the number of predictions, or 0 on a bad grant.
; ----------------------------------------------------------------------------
global engine_verify_chunk
engine_verify_chunk:
    test    edx, edx
    jz      .none
    cmp     edx, [rel g_pf_capacity]
    ja      .none
%ifdef EXPERT_LOOKAHEAD
    cmp     edx, 9
    ja      .none
%endif
    push    rbx
    push    rbp
    push    r14
    mov     ebx, edx
    mov     r14, rcx
%ifdef EXPERT_LOOKAHEAD
    cmp     dword [rel lookahead_exact], 0
    je      .prefill
    extern g_force_batched_verify
    cmp     byte [rel g_force_batched_verify], 0
    jne     .prefill
    call    exact_verify_layers
    jmp     .predict_rows
.prefill:
%endif
    extern verify_serial_dense_begin, verify_serial_dense_end
    call    verify_serial_dense_begin
    call    engine_prefill_chunk
    call    verify_serial_dense_end
%ifdef MODEL_Q2_GGUF
    ; A split dense slab gives GPU 1 its own residual even for Q4 weights.
    ; RESTORE_PRIMARY swapped the pointers back, not the final rows.
    cmp     qword [rel peer_bytes], 0
    je      .rows_ready
    call    peer_prefill_input
.rows_ready:
%endif
.predict_rows:
    xor     ebp, ebp
.row_lp:
    cmp     ebp, ebx
    jge     .done
    mov     edi, ebp
    call    engine_copy_prefill_row
    call    engine_predict_head
    mov     [r14 + rbp * 4], eax
    inc     ebp
    jmp     .row_lp
.done:
    mov     eax, ebx
    pop     r14
    pop     rbp
    pop     rbx
    ret
.none:
    xor     eax, eax
    ret

section .rodata
verify_copy_label: db "verify residual row", 0
section .text
