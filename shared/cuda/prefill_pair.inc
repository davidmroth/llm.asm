; Two complete, chronological Q4 chunks. Allocate before auto-sizing the
; expert cache so neither scheduling policy can consume CUDA's headroom.
extern g_dual_gpu, g_q2_path, g_expert_cache_budget_mb, g_exp_gpu_keep
extern engine_prefill_chunk, prefill_stage_inputs, peer_bytes, pf_profile

section .bss
alignb 8
pair_residual: resq 2
pair_ple:      resq 1
pair_span:     resd 1
pair_rest:     resd 1
pair_count:    resd 1
pair_snapshot: resb 1

%ifdef PREFILL_WIDE
%include "prefill_windows.inc"
%endif
section .text
global prefill_pair_reserve
global prefill_pair_release
global prefill_pair_bytes
global prefill_pair_adopt
global engine_prefill_group

; Free this device's pair residual. edi = device index.
prefill_pair_release:
    lea     rsi, [rel pair_residual]
    mov     rdi, [rsi + rdi*8]
    test    rdi, rdi
    jz      .out
    sub     rsp, 8
    mov     [rsp], rdi
    call    cuda_free
    mov     rdi, [rsp]
    add     rsp, 8
    lea     rsi, [rel pair_residual]
    xor     eax, eax
    cmp     rdi, [rel pair_residual]
    jne     .peer
    mov     [rel pair_residual], rax
    mov     [rel pair_ple], rax
    ret
.peer:
    mov     [rel pair_residual + 8], rax
.out:
    ret


; rax = pair residual bytes for device edi.
prefill_pair_bytes:
    mov     eax, [rel g_cfg_hc_d]
    test    edi, edi
    jnz     .sized
    add     eax, [rel g_cfg_hidden]
.sized:
    imul    rax, [rel g_pf_capacity]
    shl     rax, 2
    ret

; edi = device, rsi = device pointer. GPU 0 also records the PLE half.
prefill_pair_adopt:
    lea     rax, [rel pair_residual]
    mov     [rax + rdi*8], rsi
    test    edi, edi
    jnz     .out
    mov     eax, [rel g_cfg_hc_d]
    imul    rax, [rel g_pf_capacity]
    shl     rax, 2
    add     rax, rsi
    mov     [rel pair_ple], rax
.out:
    ret

; edi = device. GPU 1 needs a second destination only for layer-major order.
; Keep a buffer that is already reserved; otherwise try to allocate one and
; fall back to serial prefill if the request is rejected.
prefill_pair_reserve:
    cmp     byte [rel g_dual_gpu], 0
    je      .out
    cmp     qword [rel g_q2_path], 0
    jne     .out
    cmp     qword [rel g_expert_cache_budget_mb], 0
    jne     .out
    cmp     qword [rel peer_bytes], 0
    je      .out
    push    rbx
    mov     ebx, edi
    lea     rax, [rel pair_residual]
    cmp     qword [rax + rbx*8], 0
    jne     .done
    mov     edi, ebx
    call    prefill_pair_bytes
    mov     rdi, rax
    call    cuda_try_alloc
    test    rax, rax
    jz      .unavailable
    mov     rsi, rax
    mov     edi, ebx
    call    prefill_pair_adopt
    jmp     .done
.unavailable:
    lea     rax, [rel pair_residual]
    mov     qword [rax + rbx*8], 0
.done:
    pop     rbx
.out:
    ret

; eax = 1 when the pair scratch exists and profiling is off.
pair_buffers:
    cmp     byte [rel pf_profile], 0
    jne     .no
    cmp     qword [rel pair_residual], 0
    je      .no
%ifdef PREFILL_layered
    cmp     qword [rel pair_residual + 8], 0
    je      .no
%endif
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; eax = 1 when two full chunks can share the long-read schedule.
pair_ready:
    call    pair_buffers
    test    eax, eax
    jz      .skip
    cmp     dword [rel g_exp_gpu_keep], 0
    je      .skip
    mov     eax, 1
    ret
.skip:
    xor     eax, eax
    ret

; (tokens, start, available before checkpoint) -> consumed tokens.
; Size the two windows from this grant, not the worker's maximum context.
; A grant larger than one scratch buffer can use the two full peer buffers
; without shrinking the specialist cache for subsequent short requests.
engine_prefill_group:
    push    rbx
    push    r12
    push    r13
    mov     ebx, [rel g_pf_capacity]
    mov     r12, rdi
    mov     r13d, esi
    mov     dword [rel pair_count], 2
    cmp     edx, ebx
    cmovb   ebx, edx
    test    ebx, ebx
    jz      .out
    lea     eax, [rbx*2]
    cmp     edx, eax
    jb      .maybe_half
%ifdef PREFILL_WIDE
    sub     rsp, 16
    mov     [rsp], edx
%endif
    call    pair_ready
%ifdef PREFILL_WIDE
    mov     edi, [rsp]
    add     rsp, 16
%endif
    test    eax, eax
    jz      .single
    mov     [rel pair_span], ebx
    mov     [rel pair_rest], ebx
    mov     byte [rel pair_snapshot], 0
%ifdef PREFILL_WIDE
    call    plan_extra_windows
%endif
    jmp     .run
.maybe_half:
    cmp     ebx, 64
    jb      .single
    sub     rsp, 16
    mov     [rsp + 12], edx
    mov     byte [rel pair_snapshot], 1
    mov     ecx, [rel g_pf_capacity]
    shr     ecx, 1
    mov     edi, ebx
%ifdef PREFILL_layered
    cmp     edx, ebx
    jbe     .split
    ; Only the layered build reserves independent peer destinations for
    ; both windows. The half-size snapshot slots cannot hold this grant.
    call    pair_ready
    test    eax, eax
    jz      .no_half
    mov     rax, [rel peer_pf]
    cmp     rax, [rel g_d_pf_h]
    je      .no_half
    mov     byte [rel pair_snapshot], 0
    mov     ecx, ebx
    mov     edi, [rsp + 12]
.split:
%endif
    mov     esi, r13d
    mov     rdx, rsp
    call    prefill_split_chunk
    test    eax, eax
    jz      .no_half
    mov     eax, [rsp]
    mov     ecx, [rsp + 8]
    add     rsp, 16
    mov     [rel pair_span], eax
    mov     [rel pair_rest], ecx
    call    pair_buffers
    test    eax, eax
    jz      .single
.run:
    mov     rdi, r12
    mov     esi, r13d
    call    run_windows
%ifdef PREFILL_WIDE
    ; Both streams are drained and the peer joined, or no thread started.
    ; Return the loan even when the scheduler must fall back to serial.
    cmp     dword [rel pair_count], PF_WINDOWS
    jne     .returned
    sub     rsp, 16
    mov     [rsp], eax
    call    expert_cache_return_windows
    mov     eax, [rsp]
    add     rsp, 16
.returned:
%endif
    test    eax, eax
    jz      .single
    mov     ebx, [rel pair_span]
    add     ebx, [rel pair_rest]
%ifdef PREFILL_WIDE
    cmp     dword [rel pair_count], 2
    je      .out
    mov     eax, [rel g_pf_capacity]
    lea     ebx, [rbx + rax*2]
%endif
    jmp     .out
.no_half:
    add     rsp, 16
.single:
    mov     rdi, r12
    mov     esi, r13d
    mov     edx, ebx
    call    engine_prefill_chunk
.out:
    mov     eax, ebx
    pop     r13
    pop     r12
    pop     rbx
    ret

; rdi = device 0 windows, rsi = tokens, edx = start.
; Small grants use snapshots. Wider grants copy the published residual
; into each peer window on its first layer. PLE stays on card 0.
fill_chunk_pair:
    mov     eax, [rel pair_span]
%ifdef PREFILL_WIDE
    cmp     dword [rel pair_count], 2
    je      .first_size
    mov     eax, [rel g_pf_capacity]
.first_size:
%endif
    mov     rcx, [rel saved_h0]
    mov     r8, [rel saved_ple0]
    mov     r10, rsi
    mov     r11, [rel saved_h1]
    cmp     byte [rel pair_snapshot], 0
    je      .first
    mov     r11, [rel handoff]
.first:
    call    .fill
    add     rdi, WIN_SIZE
    lea     rsi, [rsi + rax*4]
    add     edx, eax
    mov     eax, [rel pair_rest]
%ifdef PREFILL_WIDE
    cmp     dword [rel pair_count], 2
    je      .second_size
    mov     eax, [rel g_pf_capacity]
.second_size:
%endif
    mov     rcx, [rel pair_residual]
    mov     r8, [rel pair_ple]
    mov     r10, rsi
    mov     r11, [rel saved_h1]
%ifdef PREFILL_layered
    mov     r11, [rel pair_residual + 8]
%endif
%ifdef PREFILL_WIDE
    cmp     dword [rel pair_count], 2
    je      .second
    call    .fill
    mov     rcx, [rel handoff]
    mov     r11, [rel wide_residual + 8]
    mov     r8, [rel wide_ple]
    call    .advance
    mov     eax, [rel pair_span]
    call    .fill
    call    .advance
    mov     eax, [rel pair_rest]
    mov     rcx, [rel wide_residual]
    add     r8, [rel wide_ple_step]
    add     r11, [rel wide_peer_step]
    jmp     .fill
.advance:
    add     rdi, WIN_SIZE
    lea     r10, [r10 + rax*4]
    add     edx, eax
    ret
.second:
%endif
    cmp     byte [rel pair_snapshot], 0
    je      .fill
    mov     r11, [rel handoff + 8]
.fill:
    mov     [rdi + WIN_B], eax
    mov     [rdi + WIN_START], edx
    mov     [rdi + WIN_SOURCE], r10
    mov     [rdi + WIN_H], rcx
    mov     [rdi + WIN_PLE], r8
    mov     [rdi + PF_WINDOWS*WIN_SIZE + WIN_B], eax
    mov     [rdi + PF_WINDOWS*WIN_SIZE + WIN_START], edx
    mov     [rdi + PF_WINDOWS*WIN_SIZE + WIN_H], r11
    mov     [rdi + PF_WINDOWS*WIN_SIZE + WIN_PLE], r8
    mov     qword [rdi + PF_WINDOWS*WIN_SIZE + WIN_SOURCE], 0
    cmp     byte [rel pair_snapshot], 0
    jne     .filled
    mov     [rdi + PF_WINDOWS*WIN_SIZE + WIN_SOURCE], rcx
.filled:
    ret

; Only the first layer on each device consumes the chunk's input.
stage_pair_input:
    mov     rsi, [rbx + WIN_SOURCE]
    test    rsi, rsi
    jz      .done
    cmp     r13d, [r12 + ST_LO]
    jne     .done
    mov     rdi, rsi
    cmp     dword [r12 + ST_DEV], 0
    je      prefill_stage_inputs
    mov     rdi, [rbx + WIN_H]
    mov     edx, [rbx + WIN_B]
    imul    edx, [rel g_cfg_hc_d]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    sub     rsp, 8
    call    cuMemcpyDtoDAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel copy_op]
    add     rsp, 8
    jmp     cuda_check_or_die
.done:
    ret
