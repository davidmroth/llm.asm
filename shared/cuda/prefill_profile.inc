; ============================================================================
; prefill_profile.inc — Asynchronous cuEvent stage profiler for prefill passes
; ============================================================================
extern cuEventCreate, cuEventRecord, cuEventElapsedTime, cuEventDestroy_v2
extern sys_clock_ns, write_f64_2dp
global pf_profile, pf_reference

section .rodata
pf_names:
%assign stages 0
%macro stage 1
    %assign stage_%1 stages
    %defstr label_text %1
    dq %%name
    [section .rodata.strings]
%%name: db label_text, " ms: ",0
    [section .rodata]
    %assign stages stages+1
%endmacro
stage host_input
stage upload
stage ple
stage mix_normalize
stage mix_down
stage mix_up_and_scale
stage mix_streams
stage mix_weights
stage mix_inject
stage projections
stage linear_gates
stage linear_attention
stage selection
stage full_attention
stage routing
stage expert_conversion
stage expert_expand
stage expert_upload
stage expert_math
stage expert_gate_up
stage expert_down
stage shared_and_merge
pf_error: db "[ERR] Prefill timing failed",10,0
pf_header: db "Prefill sample at token ",0
pf_tokens: db ", tokens: ",0
pf_newline: db 10,0
pf_scale: dq 1000000.0

%define PF_MAX_EVENTS 8192

section .bss
pf_events: resq PF_MAX_EVENTS
pf_tags: resd PF_MAX_EVENTS
pf_totals: resq stages
pf_start: resq 1
pf_count: resd 1
pf_profile: resb 1
pf_reference: resb 1
global pf_active
pf_active: resb 1

section .text
; Mark the end of a stage on the existing stream, without waiting for the GPU.
; Stages that close one kind of work for the sampled prefill timer.
%define pt_work_ple PT_WORK_SHARED
%define pt_work_mix_weights PT_WORK_MIXING
%define pt_work_mix_inject PT_WORK_MIXING
%define pt_work_projections PT_WORK_PROJECTIONS
%define pt_work_linear_gates PT_WORK_PROJECTIONS
%define pt_work_linear_attention PT_WORK_LINEAR
%define pt_work_selection PT_WORK_FULL
%define pt_work_full_attention PT_WORK_FULL
%define pt_work_routing PT_WORK_ROUTING
%define pt_work_expert_down PT_WORK_EXPERTS
%define pt_work_shared_and_merge PT_WORK_SHARED
%macro mark 1
%ifdef pt_work_%1
    PT_MARK pt_work_%1
%endif
    cmp byte [rel pf_active], 0
    je %%skip
    mov edi, stage_%1
    call pf_record
%%skip:
%endmacro

pf_fail:
    and rsp, -16
    mov edi, 2
    lea rsi, [rel pf_error]
    call write_cstr
    mov edi, 1
    call sys_exit_group

pf_record:
    push rbx
    mov ebx, [rel pf_count]
    cmp ebx, PF_MAX_EVENTS
    jae pf_fail
    mov [pf_tags + rbx*4], edi
    lea rdi, [pf_events + rbx*8]
    xor esi, esi
    call cuEventCreate
    test eax, eax
    jnz pf_fail
    mov rdi, [pf_events + rbx*8]
    mov rsi, [rel g_stream]
    call cuEventRecord
    test eax, eax
    jnz pf_fail
    inc dword [rel pf_count]
    pop rbx
    ret

pf_report:
    push rbx
    sub rsp, 16
    xor ebx, ebx
.collect:
    lea eax, [rbx+1]
    cmp eax, [rel pf_count]
    jae .release
    mov rdi, rsp
    mov rsi, [pf_events + rbx*8]
    mov rdx, [pf_events + rbx*8 + 8]
    call cuEventElapsedTime
    test eax, eax
    jnz pf_fail
    mov eax, [pf_tags + rbx*4 + 4]
    cvtss2sd xmm0, [rsp]
    addsd xmm0, [pf_totals + rax*8]
    movsd [pf_totals + rax*8], xmm0
.release:
    mov rdi, [pf_events + rbx*8]
    call cuEventDestroy_v2
    test eax, eax
    jnz pf_fail
    inc ebx
    cmp ebx, [rel pf_count]
    jb .collect
    mov edi, 2
    lea rsi, [rel pf_header]
    call write_cstr
    mov edi, 2
    mov esi, [rel g_pf_start_pos]
    call write_u64
    mov edi, 2
    lea rsi, [rel pf_tokens]
    call write_cstr
    mov edi, 2
    mov esi, [rel g_pf_B]
    call write_u64
    xor ebx, ebx
.print:
    mov edi, 2
    lea rsi, [rel pf_newline]
    call write_cstr
    cmp ebx, stages
    je .done
    mov edi, 2
    mov rsi, [pf_names + rbx*8]
    call write_cstr
    mov edi, 2
    movsd xmm0, [pf_totals + rbx*8]
    call write_f64_2dp
    inc ebx
    jmp .print
.done:
    mov dword [rel pf_count], 0
    lea rdi, [rel pf_totals]
    xor eax, eax
    mov ecx, stages
    rep stosq
    mov byte [rel pf_active], 0
    add rsp, 16
    pop rbx
    ret
