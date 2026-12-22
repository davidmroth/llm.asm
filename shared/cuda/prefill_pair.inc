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

section .text
global prefill_pair_reserve
global engine_prefill_group

; edi = device. GPU 1 needs a second destination only for layer-major order.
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
    mov     esi, [rel g_cfg_hc_d]
    test    ebx, ebx
    jnz     .allocate
    add     esi, [rel g_cfg_hidden]
.allocate:
    imul    rsi, [rel g_pf_capacity]
    shl     rsi, 2
    lea     rdi, [rel pair_residual]
    lea     rdi, [rdi + rbx*8]
    call    cuMemAlloc_v2 wrt ..plt
    test    eax, eax
    jnz     .unavailable
    test    ebx, ebx
    jnz     .done
    mov     eax, [rel g_cfg_hc_d]
    imul    rax, [rel g_pf_capacity]
    shl     rax, 2
    add     rax, [rel pair_residual]
    mov     [rel pair_ple], rax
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
; Two full chunks keep the long-read schedule. One full chunk splits into
; two halves at a DeltaNet boundary that fits the handoff slots. A short
; tail stays serial. Never split across an anchor. Fallback decisions
; precede any history change.
engine_prefill_group:
    push    rbx
    push    r12
    push    r13
    mov     ebx, [rel g_pf_capacity]
    mov     r12, rdi
    mov     r13d, esi
    cmp     edx, ebx
    cmovb   ebx, edx
    test    ebx, ebx
    jz      .out
    lea     eax, [rbx*2]
    cmp     edx, eax
    jb      .maybe_half
    call    pair_ready
    test    eax, eax
    jz      .single
    mov     dword [rel pair_span], 0
    mov     dword [rel pair_rest], 0
    mov     rdi, r12
    mov     esi, r13d
    call    run_windows
    test    eax, eax
    jz      .single
    add     ebx, ebx
    jmp     .out
.maybe_half:
    cmp     ebx, 64
    jb      .single
    sub     rsp, 16
    mov     edi, ebx
    mov     esi, r13d
    mov     rdx, rsp
    mov     rcx, [rel g_pf_capacity]
    shr     rcx, 1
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
    jz      .clear_single
    mov     rdi, r12
    mov     esi, r13d
    call    run_windows
    mov     dword [rel pair_span], 0
    mov     dword [rel pair_rest], 0
    test    eax, eax
    jz      .single
    jmp     .out
.clear_single:
    mov     dword [rel pair_span], 0
    mov     dword [rel pair_rest], 0
    jmp     .single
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
; A single chunk gives card 1 the handoff snapshot. Two full chunks keep
; the live residual. PLE stays on card 0 and is read through UVA.
fill_chunk_pair:
    mov     eax, [rel pair_span]
    test    eax, eax
    jnz     .span
    mov     eax, [rel g_pf_capacity]
.span:
    mov     rcx, [rel saved_h0]
    mov     r8, [rel saved_ple0]
    mov     r10, rsi
    mov     r11, [rel saved_h1]
    cmp     dword [rel pair_rest], 0
    je      .first
    mov     r11, [rel handoff]
.first:
    call    .fill
    add     rdi, WIN_SIZE
    lea     rsi, [rsi + rax*4]
    add     edx, eax
    mov     ecx, [rel pair_rest]
    test    ecx, ecx
    jz      .second_len
    mov     eax, ecx
.second_len:
    mov     rcx, [rel pair_residual]
    mov     r8, [rel pair_ple]
    mov     r10, rsi
    mov     r11, [rel saved_h1]
%ifdef PREFILL_layered
    mov     r11, [rel pair_residual + 8]
%endif
    cmp     dword [rel pair_rest], 0
    je      .fill
    mov     r11, [rel handoff + 8]
.fill:
    mov     [rdi + WIN_B], eax
    mov     [rdi + WIN_START], edx
    mov     [rdi + WIN_SOURCE], r10
    mov     [rdi + WIN_H], rcx
    mov     [rdi + WIN_PLE], r8
    mov     [rdi + 2*WIN_SIZE + WIN_B], eax
    mov     [rdi + 2*WIN_SIZE + WIN_START], edx
    mov     [rdi + 2*WIN_SIZE + WIN_H], r11
    mov     [rdi + 2*WIN_SIZE + WIN_PLE], r8
    mov     qword [rdi + 2*WIN_SIZE + WIN_SOURCE], 0
    cmp     dword [rel pair_rest], 0
    jne     .filled
    mov     [rdi + 2*WIN_SIZE + WIN_SOURCE], rcx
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
