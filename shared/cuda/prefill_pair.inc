; Two complete, chronological Q4 chunks. Allocate before auto-sizing the
; expert cache so neither scheduling policy can consume CUDA's headroom.
extern g_dual_gpu, g_q2_path, g_expert_cache_budget_mb, g_exp_gpu_keep
extern engine_prefill_chunk, prefill_stage_inputs, peer_bytes, pf_profile

section .bss
alignb 8
pair_residual: resq 2
pair_ple:      resq 1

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

; (tokens, start, available before checkpoint) -> consumed tokens.
; Never split a short tail or cross an anchor. All fallback decisions,
; including thread creation, precede any change to the model's history.
engine_prefill_group:
    push    rbx
    push    r12
    push    r13
    mov     ebx, [rel g_pf_capacity]
    mov     r12, rdi
    mov     r13d, esi
    cmp     edx, ebx
    cmovb   ebx, edx
    lea     eax, [rbx*2]
    cmp     edx, eax
    jb      .single
    test    ebx, ebx
    jz      .out
    cmp     byte [rel pf_profile], 0
    jne     .single
    cmp     dword [rel g_exp_gpu_keep], 0
    je      .single
    cmp     qword [rel pair_residual], 0
    je      .single
%ifdef PREFILL_layered
    cmp     qword [rel pair_residual + 8], 0
    je      .single
%endif
    call    run_windows
    test    eax, eax
    jz      .single
    add     ebx, ebx
    jmp     .out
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

; rdi = four contiguous Window descriptors, rsi = tokens, edx = start.
; Each device has independent scratch. The peer reads PLE via existing UVA
; and copies the corresponding residual into local memory after publication.
fill_chunk_pair:
    mov     eax, [rel g_pf_capacity]
    mov     rcx, [rel saved_h0]
    mov     r8, [rel saved_ple0]
    mov     r9, [rel saved_h1]
    call    .fill
    add     rdi, WIN_SIZE
    lea     rsi, [rsi + rax*4]
    add     edx, eax
    mov     rcx, [rel pair_residual]
    mov     r8, [rel pair_ple]
%ifdef PREFILL_layered
    mov     r9, [rel pair_residual + 8]
%endif
.fill:
    mov     [rdi + WIN_B], eax
    mov     [rdi + WIN_START], edx
    mov     [rdi + WIN_SOURCE], rsi
    mov     [rdi + WIN_H], rcx
    mov     [rdi + WIN_PLE], r8
    mov     [rdi + 2*WIN_SIZE + WIN_B], eax
    mov     [rdi + 2*WIN_SIZE + WIN_START], edx
    mov     [rdi + 2*WIN_SIZE + WIN_SOURCE], rcx
    mov     [rdi + 2*WIN_SIZE + WIN_H], r9
    mov     [rdi + 2*WIN_SIZE + WIN_PLE], r8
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
