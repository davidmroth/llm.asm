; Request-local measurement for the single active Flash Next worker slot.
; The pipeline bind lock protects installed-device lookups. Timers spanning
; a yield retain their own destination, never a pointer into swapped state.
bits 64
default rel
%define MOE_IMPLEMENTATION
%include "moe_account.inc"
%include "expert_dma.inc"

extern sys_clock_ns, pf_installed, g_dual_gpu
extern cuEventCreate, cuEventRecord, cuEventElapsedTime
global moe_enabled, moe_invalid, moe_reply, moe_reset
global moe_evictions, moe_evict_total, moe_record_eviction
global moe_begin, moe_end, moe_switch, moe_parallel, moe_window_wait
global moe_gpu_start, moe_gpu_end, moe_collect, moe_fence_listeners

; Between route fences: at most 512 distinct uploads and 512 compute waves.
%define POOL_SIZE 1024
struc Sample
    .begin: resq 1
    .end: resq 1
    .destination: resq 1
endstruc

section .rodata
ns_per_ms: dq 1000000.0
section .bss
alignb 64
moe_reply: resb MOE_BYTES
moe_evictions: resb MOE_EVICT_BYTES
moe_evict_total: resq 1
samples: resb 2 * POOL_SIZE * Sample_size
pending: resd 2
sample_open: resd 2
serial_start: resq 1
; Optional void (*)(uint32_t device) callbacks run after each fence.
moe_fence_listeners: resq 2
phase: resd 1
moe_enabled: resb 1
moe_invalid: resb 1
moe_parallel: resb 1
alignb 8
; Per-device spans allow staging copies to drop the pipeline bind lock.
stage_wall: resq 2
stage_cpu: resq 2
stage_faults: resq 2
stage_helper_faults: resq 2

section .text
moe_reset:
    cmp byte [moe_enabled], 0
    je .done
    xor eax, eax
    mov [moe_invalid], al
    mov [pending], rax
    mov [sample_open], rax
    lea rdi, [moe_reply]
    mov ecx, MOE_BYTES / 8
    rep stosq
    lea rdi, [moe_evictions]
    mov ecx, MOE_EVICT_BYTES / 8
    rep stosq
    mov qword [moe_evict_total], 0
.done:
    ret

; edi = evicted key (layer * 512 + eid). Safe no-op when disabled or out of range.
moe_record_eviction:
    cmp byte [moe_enabled], 0
    je .done
    cmp edi, MOE_KEYS
    jae .done
    inc qword [moe_evict_total]
    lea rcx, [moe_evictions]
    cmp dword [rcx + rdi * 4], 0xFFFFFFFF
    je .done
    inc dword [rcx + rdi * 4]
.done:
    ret

; Returns the active card in rax, device index in edx.
current_card:
    mov edx, [pf_installed]
    imul eax, edx, MoeCard_size
    add eax, [phase]
    lea rax, [moe_reply + rax]
    ret

; Observe routes before partitioning, admission, reordering or wave replay.
; The worker negotiates this layout only for the 48 x 512 host-cache model.
extern expert_count_routes, g_exp_key_to_slot
global moe_prefill_routes, moe_decode_routes
section .bss
route_counts: resd 512
section .text

; edi = layer, rsi = downloaded task table (including header)
moe_prefill_routes:
    cmp byte [moe_enabled], 0
    je .skip
    cmp edi, 48
    jae timing_unavailable
    mov ecx, [rsi]
    cmp ecx, PF_TASKS_MAX_BYTES / 16
    jae timing_unavailable
    push rdi
    mov rdx, rsi
    mov esi, 512
    lea rdi, [route_counts]
    call expert_count_routes
    pop rdi
    call route_base
    xor esi, esi
.next:
    mov ecx, [route_counts + rsi*4]
    test ecx, ecx
    jz .advance
    call add_picks
.advance:
    inc esi
    cmp esi, 512
    jb .next
.skip:
    ret

; edi = layer, rsi = downloaded IDs, edx = top k
moe_decode_routes:
    cmp byte [moe_enabled], 0
    je .skip
    mov r9, rsi
    mov r10d, edx
    call route_base
    mov ecx, 1
.next:
    test r10d, r10d
    jz .skip
    dec r10d
    mov esi, [r9 + r10*4]
    cmp esi, 512
    jae timing_unavailable
    call add_picks
    jmp .next
.skip:
    ret

route_base:
    shl edi, 9
    mov r8, [g_exp_key_to_slot]
    jmp current_card

add_picks:
    lea edx, [edi + esi]
    add [moe_reply + 4*MoeCard_size + rdx*4], ecx
    add [rax + MoeCard.picks], rcx
    cmp dword [r8 + rdx*4], 0
    jl .cold
    add [rax + MoeCard.cached_picks], rcx
.cold:
    ret

; Start only after the grant arrives. Never count client/sampling delays.
moe_begin:
    mov [phase], edi
    mov byte [moe_parallel], 0
    cmp byte [moe_enabled], 0
    je .done
    sub rsp, 8
    call sys_clock_ns
    mov [serial_start], rax
    add rsp, 8
.done:
    ret

; At each existing serial stream fence the opposite card was waiting
; for the installed card. Parallel windows measure actual handoff waits.
moe_switch:
    sub rsp, 8
    call moe_collect
    add rsp, 8
moe_end:
    cmp byte [moe_enabled], 0
    je .done
    cmp byte [g_dual_gpu], 0
    je .done
    cmp byte [moe_parallel], 0
    jne .done
    sub rsp, 8
    call sys_clock_ns
    add rsp, 8
    mov rdx, rax
    sub rdx, [serial_start]
    mov [serial_start], rax
    mov ecx, [pf_installed]
    xor ecx, 1
    imul ecx, MoeCard_size
    add ecx, [phase]
    add [moe_reply + rcx + MoeCard.peer_ns], rdx
.done:
    ret

; rdi = time at entry to the GPU 1 window wait.
moe_window_wait:
    push rdi
    call sys_clock_ns
    pop rdi
    sub rax, rdi
    add [moe_reply + MoeCard_size + MoeCard.peer_ns], rax
    ret

; A mapped-file stall has no separate read call. Attribute off-CPU time
; only when this thread incurred major faults inside the staging copy.
; Spans are keyed by pf_installed so copies may yield the pipeline bind lock.
global moe_stage_begin, moe_stage_end
moe_stage_begin:
    cmp byte [moe_enabled], 0
    je .done
    push rbx
    mov ebx, [pf_installed]
    and ebx, 1
    call thread_faults
    mov [stage_faults + rbx*8], rax
    mov qword [stage_helper_faults + rbx*8], 0
    call thread_cpu_ns
    mov [stage_cpu + rbx*8], rax
    call sys_clock_ns
    mov [stage_wall + rbx*8], rax
    pop rbx
.done:
    ret

; rdi = major faults taken by copy helpers inside the open staging span.
global moe_stage_helper_faults
moe_stage_helper_faults:
    mov eax, [pf_installed]
    and eax, 1
    mov [stage_helper_faults + rax*8], rdi
    ret

; rdi = bundle bytes. Leave ordinary scheduling gaps unattributed.
moe_stage_end:
    cmp byte [moe_enabled], 0
    je .skip
    push rbx
    push r12
    push r13
    push rdi
    sub rsp, 8
    mov r13d, [pf_installed]
    and r13d, 1
    call sys_clock_ns
    sub rax, [stage_wall + r13*8]
    mov rbx, rax
    call thread_cpu_ns
    sub rax, [stage_cpu + r13*8]
    cmp rax, rbx
    cmova rax, rbx
    sub rbx, rax
    mov r12, rax
    call thread_faults
    sub rax, [stage_faults + r13*8]
    add rax, [stage_helper_faults + r13*8]
    mov rcx, rax
    call current_card
    add rsp, 8
    pop rdi
    inc qword [rax + MoeCard.uploads]
    add [rax + MoeCard.bytes], rdi
    add [rax + MoeCard.stage_ns], r12
    test rcx, rcx
    jz .done
    add [rax + MoeCard.faults], rcx
    add [rax + MoeCard.drive_ns], rbx
.done:
    pop r13
    pop r12
    pop rbx
.skip:
    ret

thread_faults:
    sub rsp, 144                    ; Linux x86-64 struct rusage
    mov eax, 98                     ; getrusage(RUSAGE_THREAD)
    mov edi, 1
    mov rsi, rsp
    syscall
    test eax, eax
    jnz .invalid
    mov rax, [rsp + 72]             ; ru_majflt
    add rsp, 144
    ret
.invalid:
    add rsp, 144
    jmp timing_unavailable

thread_cpu_ns:
    sub rsp, 16
    mov eax, 228                    ; clock_gettime(CLOCK_THREAD_CPUTIME_ID)
    mov edi, 3
    mov rsi, rsp
    syscall
    test eax, eax
    jnz .invalid
    imul rax, [rsp], 1000000000
    add rax, [rsp + 8]
    add rsp, 16
    ret
.invalid:
    add rsp, 16
timing_unavailable:
    mov byte [moe_invalid], 1
    xor eax, eax
    ret

; Reuse timing-enabled events for the life of each CUDA context.
; rdi = stream, esi = MoeCard field. No GPU wait or stream change.
moe_gpu_start:
    cmp byte [moe_enabled], 1
    jne .skip
    cmp byte [moe_invalid], 0
    jne .skip
    push rbx
    push r12
    push r13
    mov r12, rdi
    call current_card
    lea r13, [rax + rsi]
    call next_sample
    jc .failed
    mov [rbx + Sample.destination], r13
    lea rdi, [rbx + Sample.begin]
    call record_event
    test eax, eax
    jnz .failed
    mov edx, [pf_installed]
    mov dword [sample_open + rdx*4], 1
    jmp .out
.failed:
    mov byte [moe_invalid], 1
.out:
    pop r13
    pop r12
    pop rbx
.skip:
    ret

; rdi = same stream, before the caller can yield the device binding.
moe_gpu_end:
    cmp byte [moe_enabled], 1
    jne .skip
    cmp byte [moe_invalid], 0
    jne .skip
    push rbx
    push r12
    push r13
    mov r12, rdi
    mov edx, [pf_installed]
    mov r13d, edx
    call next_sample
    jc .failed
    lea rdi, [rbx + Sample.end]
    call record_event
    test eax, eax
    jnz .failed
    inc dword [pending + r13*4]
    mov dword [sample_open + r13*4], 0
    jmp .out
.failed:
    mov edx, [pf_installed]
    mov dword [sample_open + rdx*4], 0
    mov byte [moe_invalid], 1
.out:
    pop r13
    pop r12
    pop rbx
.skip:
    ret

next_sample:
    mov eax, [pending + rdx*4]
    cmp eax, POOL_SIZE
    jae .full
    imul edx, POOL_SIZE
    add eax, edx
    imul eax, Sample_size
    lea rbx, [samples + rax]
    clc
    ret
.full:
    stc
    ret

record_event:
    cmp qword [rdi], 0
    jne .ready
    push rdi
    xor esi, esi
    call cuEventCreate wrt ..plt
    pop rdi
    test eax, eax
    jnz .done
.ready:
    mov rdi, [rdi]
    mov rsi, r12
    jmp cuEventRecord wrt ..plt
.done:
    ret

; Called only after an existing compute fence, including the joins from
; the copy stream. A timing error drops the sample, never the reply.
moe_collect:
    mov rax, [moe_fence_listeners]
    or rax, [moe_fence_listeners + 8]
    jnz notify_fence
collect_samples:
    cmp byte [moe_enabled], 0
    je .skip
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 8
    mov eax, [pf_installed]
    mov r14d, eax
    xor r12d, r12d
    xchg r12d, [pending + rax*4]
    mov r13d, r12d
    imul eax, POOL_SIZE * Sample_size
    lea rbx, [samples + rax]
.loop:
    test r12d, r12d
    jz .keep_open
    mov rdi, rsp
    mov rsi, [rbx + Sample.begin]
    mov rdx, [rbx + Sample.end]
    call cuEventElapsedTime wrt ..plt
    test eax, eax
    jnz .failed
    cvtss2sd xmm0, [rsp]
    mulsd xmm0, [ns_per_ms]
    cvtsd2si rax, xmm0
    mov rdx, [rbx + Sample.destination]
    add [rdx], rax
    add rbx, Sample_size
    dec r12d
    jmp .loop
.failed:
    mov byte [moe_invalid], 1
.keep_open:
    ; decode_pair can switch cards after moe_gpu_start and before moe_gpu_end.
    ; Keep that unfinished sample in slot 0 so the matching end still lands on it.
    cmp dword [sample_open + r14*4], 0
    je .done
    mov eax, r14d
    imul eax, POOL_SIZE * Sample_size
    lea rdi, [samples + rax]
    mov eax, r13d
    imul eax, Sample_size
    lea rsi, [rdi + rax]
    mov rax, [rsi + Sample.begin]
    mov [rdi + Sample.begin], rax
    mov rax, [rsi + Sample.end]
    mov [rdi + Sample.end], rax
    mov rax, [rsi + Sample.destination]
    mov [rdi + Sample.destination], rax
.done:
    add rsp, 8
    pop r14
    pop r13
    pop r12
    pop rbx
.skip:
    ret

notify_fence:
    push rbx
    call collect_samples
    xor ebx, ebx
.next:
    mov rax, [moe_fence_listeners + rbx*8]
    test rax, rax
    jz .skip
    mov edi, [pf_installed]
    call rax
.skip:
    inc ebx
    cmp ebx, 2
    jb .next
    pop rbx
    ret
