; prefill_pipeline.asm — Chronological windows across the dual-GPU layer split.
; Each layer runs every window before the next layer starts, so the second
; window reuses the experts the first window just pinned. GPU 0 copies that
; window's residual after its last early layer. GPU 1 waits until the copy
; is visible. A cross-device stream wait did not keep that order, so the
; wait is on the host.

bits 64
default rel

%include "engine_state.inc"

extern prefill_split_chunk
extern prefill_bind_init
extern prefill_bind_enter
extern prefill_bind_leave
extern prefill_yield_sync
extern prefill_yield_event
extern prefill_window_publish
extern prefill_window_wait
%ifdef MOE_ACCOUNT
%include "moe_account.inc"
extern sys_clock_ns
%endif
extern pf_window_ready
extern prefill_layer_range
extern expert_cache_begin_layer_pair
extern expert_cache_end_layer_pair
extern g_pf_pipeline
extern g_pf_force_serial
extern pthread_create
extern pthread_join
extern cuda_try_alloc
extern cuda_free
extern cuMemcpyDtoDAsync_v2
extern cuEventCreate
extern cuEventDestroy_v2
extern cuEventRecord
extern cuStreamWaitEvent
extern cuCtxSetCurrent
extern g_engine_rt
extern cuda_stream_sync
extern prefill_dump_residual
extern g_pf_dump
extern cuda_check_or_die
extern peer_rt
extern peer_pf
extern split_layer
extern pf_active
extern g_layer_descs

%define WIN_B      0
%define WIN_START  4
%define WIN_SOURCE 8
%define WIN_H      16
%define WIN_PLE    24
%define WIN_SIZE   32
%define ST_DEV     0
%define ST_LO      4
%define ST_HI      8
%define ST_LIN     12
%define ST_FULL    16
%define ST_NWIN    20
%define ST_WINS    24
%define ST_SIZE    32
%define PEER_WINS  (32 + PF_WINDOWS * WIN_SIZE)
%define STAGE0     (PEER_WINS + PF_WINDOWS * WIN_SIZE)
%define STAGE1     (STAGE0 + ST_SIZE)
%define TOKENS     (STAGE1 + ST_SIZE)
%define START_POS  (TOKENS + 8)
%define RUN_FRAME  (TOKENS + 24)

section .bss
alignb 8
global g_pf_skip_restore
g_pf_skip_restore:  resb 1
handoff_ready:      resb 1
saved_active:       resb 1
alignb 8
handoff:            resq 2
events:             resq PF_WINDOWS
win_bytes:          resq 1
saved_b:            resd 1
saved_start:        resd 1
alignb 8
saved_h0:           resq 1
saved_h1:           resq 1
saved_ple0:         resq 1
saved_ple1:         resq 1
stage_thread:       resq 1

section .rodata
ev_op:      db "cuEventCreate", 0
ev_destroy_op: db "cuEventDestroy_v2", 0
copy_op:    db "cuMemcpyDtoDAsync_v2", 0
wait_op:    db "cuStreamWaitEvent", 0
rec_op:     db "cuEventRecord", 0
ctx_op:     db "cuCtxSetCurrent", 0

section .text
global prefill_run_windows
%ifdef PREFILL_PAIR
%include "prefill_pair.inc"
%endif

; int prefill_run_windows(void)
; Returns 1 when both windows ran. Returns 0 to keep the serial layer loop.
prefill_run_windows:
    xor     edi, edi
run_windows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, RUN_FRAME
    mov     [rsp + TOKENS], rdi
    mov     [rsp + START_POS], esi
    cmp     byte [rel g_pf_force_serial], 0
    jne     .fallback
    call    prefill_bind_init
    cmp     qword [rsp + TOKENS], 0
    jne     .save
    call    ensure_handoff
    test    eax, eax
    jz      .fallback
.save:
    mov     edi, [rel g_pf_B]
    mov     esi, [rel g_pf_start_pos]
    mov     [rel saved_b], edi
    mov     [rel saved_start], esi
    cmp     qword [rsp + TOKENS], 0
    jne     .buffers
    mov     rcx, [rel g_pf_capacity]
    shr     rcx, 1
    lea     rdx, [rsp]
    call    prefill_split_chunk
    test    eax, eax
    jz      .fallback
.buffers:
    mov     rax, [rel g_d_pf_h]
    mov     [rel saved_h0], rax
    mov     rax, [rel g_d_pf_ple_emb]
    mov     [rel saved_ple0], rax
    mov     rax, [rel peer_pf]
    mov     [rel saved_h1], rax
    mov     rax, [rel peer_pf + 128]
    mov     [rel saved_ple1], rax
%ifdef PREFILL_PAIR
    mov     rsi, [rsp + TOKENS]
    test    rsi, rsi
    jz      .subwindows
    cmp     byte [rel pair_snapshot], 0
    je      .fill_pair
    call    ensure_handoff
    test    eax, eax
    jz      .fallback
.fill_pair:
    mov     rsi, [rsp + TOKENS]
    lea     rdi, [rsp + 32]
    mov     edx, [rsp + START_POS]
    call    fill_chunk_pair
    mov     ebp, [rel pair_count]
    jmp     .stages
.subwindows:
%endif
    lea     rdi, [rsp + 32]
    xor     esi, esi
    call    fill_device_windows
    lea     rdi, [rsp + PEER_WINS]
    mov     esi, 1
    call    fill_device_windows
    mov     ebp, 2
.stages:
    call    count_prefix
    mov     r12d, eax
    mov     r13d, edx
    lea     rax, [rsp + STAGE0]
    mov     dword [rax + ST_DEV], 0
    mov     dword [rax + ST_LO], 0
    mov     ecx, [rel split_layer]
    mov     [rax + ST_HI], ecx
    mov     dword [rax + ST_LIN], 0
    mov     dword [rax + ST_FULL], 0
    mov     [rax + ST_NWIN], ebp
    lea     rdx, [rsp + 32]
    mov     [rax + ST_WINS], rdx
    lea     rbx, [rsp + STAGE1]
    mov     dword [rbx + ST_DEV], 1
    mov     [rbx + ST_LO], ecx
    mov     eax, [rel g_cfg_nlayers]
    mov     [rbx + ST_HI], eax
    mov     [rbx + ST_LIN], r12d
    mov     [rbx + ST_FULL], r13d
    mov     [rbx + ST_NWIN], ebp
    lea     rdx, [rsp + PEER_WINS]
    mov     [rbx + ST_WINS], rdx
    mov     al, [rel pf_active]
    mov     [rel saved_active], al
    mov     byte [rel pf_active], 0
    mov     dword [rel pf_window_ready], 0
    mov     byte [rel g_pf_pipeline], 1
    lea     rdi, [rel stage_thread]
    xor     esi, esi
    lea     rdx, [rel prefill_stage_thread]
    mov     rcx, rbx
    call    pthread_create wrt ..plt
    test    eax, eax
    jnz     .thread_fail
%ifdef MOE_ACCOUNT
    mov     byte [rel moe_parallel], 1
%endif
    lea     rdi, [rsp + STAGE0]
    call    run_stage
    mov     rdi, [rel stage_thread]
    xor     esi, esi
    call    pthread_join wrt ..plt
    mov     byte [rel g_pf_pipeline], 0
    call    restore_residuals
    mov     eax, [rel saved_b]
    mov     [rel g_pf_B], eax
    mov     eax, [rel saved_start]
    mov     [rel g_pf_start_pos], eax
    mov     al, [rel saved_active]
    mov     [rel pf_active], al
    mov     eax, 1
    jmp     .out
.thread_fail:
    mov     byte [rel g_pf_pipeline], 0
    mov     al, [rel saved_active]
    mov     [rel pf_active], al
.fallback:
    xor     eax, eax
.out:
    add     rsp, RUN_FRAME
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; GPU 1 thread. rdi = Stage *.
prefill_stage_thread:
    push    rbx
    mov     rbx, rdi
    lea     rdi, [rel peer_rt]
    mov     rdi, [rdi + 8]
    call    cuCtxSetCurrent wrt ..plt
    mov     edi, eax
    lea     rsi, [rel ctx_op]
    call    cuda_check_or_die
    mov     rdi, rbx
    call    run_stage
    xor     eax, eax
    pop     rbx
    ret

; rdi = Stage *
; Layer-major order keeps a layer's experts hot across both windows. A
; single chunk always uses that order. A full-chunk pipeline can still
; traverse the whole stage when the windows are already two chunks.
run_stage:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rdi
    mov     eax, [r12 + ST_LIN]
    mov     [rsp], eax
    mov     eax, [r12 + ST_FULL]
    mov     [rsp + 4], eax
    mov     r13d, [r12 + ST_LO]
.layer:
    cmp     r13d, [r12 + ST_HI]
    jge     .synced
    xor     r14d, r14d
.win:
    cmp     r14d, [r12 + ST_NWIN]
    jge     .next_layer
    mov     edi, [r12 + ST_DEV]
    call    prefill_bind_enter
    cmp     dword [r12 + ST_DEV], 0
    je      .armed
    cmp     r13d, [r12 + ST_LO]
    jne     .armed
%ifdef MOE_ACCOUNT
    cmp     byte [rel moe_enabled], 0
    je      .plain_wait
    call    sys_clock_ns
    mov     r15, rax
    mov     edi, r14d
    call    await_window
    mov     rdi, r15
    call    moe_window_wait
    jmp     .armed
.plain_wait:
%endif
    mov     edi, r14d
    call    await_window
.armed:
    mov     rax, r14
    shl     rax, 5
    add     rax, [r12 + ST_WINS]
    mov     rbx, rax
    mov     eax, [rbx + WIN_B]
    mov     [rel g_pf_B], eax
    mov     eax, [rbx + WIN_START]
    mov     [rel g_pf_start_pos], eax
    mov     rax, [rbx + WIN_H]
    mov     [rel g_d_pf_h], rax
    mov     rax, [rbx + WIN_PLE]
    mov     [rel g_d_pf_ple_emb], rax
%ifdef PREFILL_PAIR
    call    stage_pair_input
%endif
    mov     esi, r13d
    inc     esi
%ifdef PREFILL_pipeline
    ; A single chunk stays on one layer at a time so the second half finds
    ; the specialists the first half just loaded. A full-stage window would
    ; drop them before the second half returned.
%ifdef PREFILL_PAIR
    cmp     byte [rel pair_snapshot], 0
    jne     .range_ready
%endif
    cmp     qword [rbx + WIN_SOURCE], 0
    cmovne  esi, [r12 + ST_HI]
.range_ready:
%endif
    mov     [rsp + 8], esi
    ; A stage-wide pass visits other layers before its second window.
    ; Only adjacent windows of the same layer share a retention decision.
    lea     eax, [r13 + 1]
    cmp     esi, eax
    jne     .run_range
    test    r14d, r14d
    jnz     .run_range
    mov     edi, [r12 + ST_DEV]
    call    expert_cache_begin_layer_pair
.run_range:
    mov     edi, r13d
    mov     esi, [rsp + 8]
    mov     edx, [rsp]
    mov     ecx, [rsp + 4]
    call    prefill_layer_range
%ifdef PREFILL_WIDE
    call    prefetch_next_window_layer
%endif
    lea     eax, [r14 + 1]
    cmp     eax, [r12 + ST_NWIN]
    jne     .range_done
    lea     eax, [r13 + 1]
    cmp     [rsp + 8], eax
    jne     .range_done
    call    expert_cache_end_layer_pair
.range_done:
    mov     eax, [r12 + ST_HI]
    cmp     [rsp + 8], eax
    jne     .unlock
    cmp     dword [r12 + ST_DEV], 0
    jne     .late_dump
%ifdef PREFILL_PAIR
    cmp     byte [rel pair_snapshot], 0
    jne     .copy_residual
%endif
    cmp     qword [rbx + WIN_SOURCE], 0
    jne     .publish
.copy_residual:
    mov     rax, r14
    lea     r10, [rel handoff]
    mov     rdi, [r10 + rax*8]
    mov     rsi, [rbx + WIN_H]
    mov     eax, [rbx + WIN_B]
    imul    eax, [rel g_cfg_hc_d]
    shl     rax, 2
    mov     rdx, rax
    mov     rcx, [rel g_stream]
    call    cuMemcpyDtoDAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel copy_op]
    call    cuda_check_or_die
.publish:
%ifdef PREFILL_WIDE
    cmp     dword [r12 + ST_NWIN], 2
    jbe     .sync_window
    call    record_window
    jmp     .signal
.sync_window:
%endif
    mov     rdi, [rel g_stream]
    call    prefill_yield_sync
.signal:
    mov     edi, r14d
    call    prefill_window_publish
    lea     r15d, [r14d + r14d + 2]
    jmp     .dump_rows
.late_dump:
    lea     r15d, [r14d + r14d + 3]
.dump_rows:
    cmp     byte [rel g_pf_dump], 0
    je      .unlock
    mov     rdi, [rel g_stream]
    call    prefill_yield_sync
    cmp     dword [r12 + ST_DEV], 0
    jne     .late_ptr
    cmp     qword [rbx + WIN_SOURCE], 0
    jne     .late_ptr
    mov     rax, r14
    lea     r10, [rel handoff]
    mov     rdi, [r10 + rax*8]
    jmp     .have_ptr
.late_ptr:
    mov     rdi, [rbx + WIN_H]
.have_ptr:
    mov     esi, [rbx + WIN_B]
    mov     edx, r15d
    call    prefill_dump_residual
.unlock:
    call    prefill_bind_leave
    inc     r14d
    jmp     .win
.next_layer:
    mov     eax, [rsp + 8]
    cmp     eax, [r12 + ST_HI]
    je      .synced
    mov     rax, r13
    imul    rax, LD_SIZE
    add     rax, [rel g_layer_descs]
    cmp     dword [rax + LD_LAYER_TYPE], LAYER_FULL_ATTN
    jne     .count_lin
    inc     dword [rsp + 4]
    jmp     .advance_layer
.count_lin:
    inc     dword [rsp]
.advance_layer:
    inc     r13d
    jmp     .layer
.synced:
    mov     edi, [r12 + ST_DEV]
    call    prefill_bind_enter
    mov     rdi, [rel g_stream]
    call    prefill_yield_sync
%ifdef MOE_ACCOUNT
    call    moe_collect
%endif
    call    prefill_bind_leave
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Wait for the producer to publish before synchronizing its event: an
; unrecorded CUDA event would otherwise succeed immediately.
await_window:
%ifdef PREFILL_WIDE
    cmp     dword [r12 + ST_NWIN], 2
    jbe     prefill_window_wait
    sub     rsp, 8
    call    prefill_window_wait
    lea     rax, [rel events]
    mov     rdi, [rax + r14*8]
    call    prefill_yield_event
    mov     edi, eax
    lea     rsi, [rel wait_op]
    add     rsp, 8
    jmp     cuda_check_or_die
%else
    jmp     prefill_window_wait
%endif

; edi = destination wins, esi = device (0 uses the uploaded residual, 1 the handoff).
fill_device_windows:
    mov     qword [rdi + WIN_SOURCE], 0
    mov     qword [rdi + WIN_SIZE + WIN_SOURCE], 0
    mov     eax, [rsp + 8]
    mov     [rdi + WIN_B], eax
    mov     eax, [rsp + 12]
    mov     [rdi + WIN_START], eax
    mov     eax, [rsp + 16]
    mov     [rdi + WIN_SIZE + WIN_B], eax
    mov     eax, [rsp + 20]
    mov     [rdi + WIN_SIZE + WIN_START], eax
    test    esi, esi
    jnz     .peer
    mov     rax, [rel saved_h0]
    mov     [rdi + WIN_H], rax
    mov     rax, [rel saved_ple0]
    mov     [rdi + WIN_PLE], rax
    mov     ecx, [rdi + WIN_B]
    mov     eax, [rel g_cfg_hc_d]
    imul    rax, rcx
    mov     rcx, rax
    shl     rcx, 2
    add     rcx, [rel saved_h0]
    mov     [rdi + WIN_SIZE + WIN_H], rcx
    mov     r8, [rel saved_ple0]
    test    r8, r8
    jz      .ple0
    mov     ecx, [rdi + WIN_B]
    mov     eax, [rel g_cfg_hidden]
    imul    rax, rcx
    shl     rax, 2
    add     r8, rax
.ple0:
    mov     rax, r8
    mov     [rdi + WIN_SIZE + WIN_PLE], rax
    ret
.peer:
    mov     rax, [rel handoff]
    mov     [rdi + WIN_H], rax
    mov     rax, [rel handoff + 8]
    mov     [rdi + WIN_SIZE + WIN_H], rax
    mov     r8, [rel saved_ple0]
    mov     [rdi + WIN_PLE], r8
    test    r8, r8
    jz      .ple1
    mov     ecx, [rsp + 8]
    mov     eax, [rel g_cfg_hidden]
    imul    rax, rcx
    shl     rax, 2
    add     r8, rax
.ple1:
    mov     rax, r8
    mov     [rdi + WIN_SIZE + WIN_PLE], rax
    ret

; eax = linear layers before the split, edx = full-attention layers.
count_prefix:
    xor     eax, eax
    xor     edx, edx
    xor     ecx, ecx
.scan:
    cmp     ecx, [rel split_layer]
    jge     .scanned
    mov     r8, rcx
    imul    r8, LD_SIZE
    add     r8, [rel g_layer_descs]
    cmp     dword [r8 + LD_LAYER_TYPE], LAYER_FULL_ATTN
    jne     .lin
    inc     edx
    jmp     .next
.lin:
    inc     eax
.next:
    inc     ecx
    jmp     .scan
.scanned:
    ret

global release_handoff
release_handoff:
    cmp     byte [rel handoff_ready], 0
    je      .done
    push    rbx
    mov     rdi, [rel handoff]
    test    rdi, rdi
    jz      .events
    call    cuda_free
.events:
    xor     ebx, ebx
.destroy:
    lea     rax, [rel events]
    mov     rdi, [rax + rbx*8]
    mov     qword [rax + rbx*8], 0
    call    cuEventDestroy_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel ev_destroy_op]
    call    cuda_check_or_die
    inc     ebx
    cmp     ebx, PF_WINDOWS
    jb      .destroy
    xor     eax, eax
    mov     [rel handoff], rax
    mov     [rel handoff + 8], rax
    mov     [rel win_bytes], rax
    mov     byte [rel handoff_ready], 0
    pop     rbx
.done:
    ret

global ensure_handoff
ensure_handoff:
    push    rbx
    cmp     byte [rel handoff_ready], 0
    jne     .ok
    mov     eax, [rel g_cfg_hc_d]
    test    eax, eax
    jz      .no
    mov     rcx, [rel g_pf_capacity]
    shr     rcx, 1
    test    rcx, rcx
    jz      .no
    imul    rax, rcx
    shl     rax, 2
    mov     [rel win_bytes], rax
    shl     rax, 1
    mov     rdi, rax
    call    cuda_try_alloc
    test    rax, rax
    jz      .no
    mov     [rel handoff], rax
    add     rax, [rel win_bytes]
    mov     [rel handoff + 8], rax
    xor     ebx, ebx
.create:
    lea     rdi, [rel events]
    lea     rdi, [rdi + rbx*8]
    mov     esi, 2
    call    cuEventCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel ev_op]
    call    cuda_check_or_die
    inc     ebx
    cmp     ebx, PF_WINDOWS
    jb      .create
    mov     byte [rel handoff_ready], 1
.ok:
    mov     eax, 1
    pop     rbx
    ret
.no:
    xor     eax, eax
    pop     rbx
    ret

restore_residuals:
    sub     rsp, 8
    xor     edi, edi
    call    prefill_bind_enter
    mov     rax, [rel saved_h0]
    mov     [rel g_d_pf_h], rax
    mov     rax, [rel saved_ple0]
    mov     [rel g_d_pf_ple_emb], rax
    call    prefill_bind_leave
    mov     edi, 1
    call    prefill_bind_enter
    mov     rax, [rel saved_h1]
    mov     [rel g_d_pf_h], rax
    mov     rax, [rel saved_ple1]
    mov     [rel g_d_pf_ple_emb], rax
    call    prefill_bind_leave
    xor     edi, edi
    call    prefill_bind_enter
    add     rsp, 8
    jmp     prefill_bind_leave
