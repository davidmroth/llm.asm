; expert_cpu.asm — Run light Q4 expert misses on AVX2 workers.
; A long prompt keeps specialists used by at most 32 tokens here, in
; batches of 8 that share one weight read, while the cards do the rest.
; Workers share one queue. Each GPU has its own host buffers and leftover count.

bits 64
default rel

%include "engine_state.inc"
%include "expert_dma.inc"
%include "expert_partition.inc"

%define RARE_CAP        1024
; Each card can have RARE_CAP single-row tasks outstanding at once.
%define QUEUE_CAP       (2 * RARE_CAP)
%define MAX_TOPK        16
%define MAX_INTER       8192
%ifdef FAST_CPU_OFFLOAD
%define MAX_WORKERS     16
%else
%define MAX_WORKERS     8
%endif
%define TASK_STRIDE     256
%define TQ_GUW          0
%define TQ_GUS          8
%define TQ_UPW          16
%define TQ_UPS          24
%define TQ_DNW          32
%define TQ_DNS          40
%define TQ_X            48
%define TQ_OUT          56
%define TQ_W            64
%define TQ_HID          68
%define TQ_INT          72
%define TQ_DEV          76
%define TQ_N            80
%define TQ_X0           88
%define TQ_OUT0         152
%define TQ_W0           216
%define LINK_NUM        254
%define LINK_DEN        10

extern q4_gemv
extern q4_gemm_n
%ifdef FAST_CPU_OFFLOAD
extern q4_gemm_n_avx2
extern expert_cpu_calibrate_cutoff
%endif
extern expert_silu
extern expert_partition
extern expert_rank_admit
extern expert_count_routes
extern g_exp_per_layer
extern g_exp_quota_armed
extern g_exp_layer_q
extern g_exp_local_layers
extern g_layer_cursor
extern g_exp_swap_base
extern g_local_slots
extern pthread_mutex_init
extern pthread_mutex_lock
extern pthread_mutex_unlock
extern pthread_cond_init
extern pthread_cond_wait
extern pthread_cond_broadcast
extern pthread_create
extern sys_mmap_anon
extern sys_clock_ns
extern cuda_dtoh_async
extern cuda_htod_async
extern prefill_yield_sync
extern prefill_bind_drop
extern prefill_bind_take
extern pf_installed
extern g_exp_dma_base
extern g_exp_key_to_slot
extern g_exp_host_base
extern g_exp_bundle_bytes
extern g_exp_off_gu_ws
extern g_exp_off_dn_wq
extern g_exp_off_dn_ws
extern g_pf_cur_ld
extern g_pf_cur_layer
extern g_pf_wave_total
extern g_d_pf_moe_tok_idx
extern g_d_pf_moe_sorted_w

section .bss
alignb 8
global g_cpu_expert_off
g_cpu_expert_off:   resb 1
cpu_ready:          resb 1
alignb 8
g_rare_cutoff:      resd 1
nworkers:           resd 1
q_mu:               resb 64
q_work:             resb 64
q_done:             resb 64
q_head:             resd 1
q_count:            resd 1
job_open:           resd 2
job_left:           resd 2
job_active:         resb 2
alignb 8
job_nout:           resd 2
job_hidden:         resd 2
worker_arg:         resq MAX_WORKERS
tasks:              resb TASK_STRIDE * QUEUE_CAP
host_tok:           resq 2
host_flat:          resq 2
host_w:             resq 2
host_x:             resq 2
host_out:           resq 2
host_slots:         resq 2
rare_buf:           resq 2
temp_base:          resq 1
heat_counts:        resd 1024
admit_mask:         resb 1024
rank_arg:           resb 24
rare_limit:         resd 2
rare_ntot:          resd 2
rare_resume_tile:   resd 2
rare_resume_pos:    resd 2

section .text
global expert_cpu_init
global expert_cpu_enabled
global expert_cpu_submit
global expert_cpu_finish
global expert_cpu_idle

expert_cpu_init:
    cmp     byte [rel cpu_ready], 0
    jne     .done
    cmp     byte [rel g_cpu_expert_off], 0
    jne     .done
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .done
    push    rbx
    push    r12
    push    r13
%ifdef FAST_CPU_OFFLOAD
    call    choose_workers
%endif
    call    calibrate_cutoff
    cmp     dword [rel g_rare_cutoff], 0
    je      .fail
    call    map_host_buffers
    test    eax, eax
    jz      .fail
    lea     rdi, [rel q_mu]
    xor     esi, esi
    call    pthread_mutex_init wrt ..plt
    lea     rdi, [rel q_work]
    xor     esi, esi
    call    pthread_cond_init wrt ..plt
    lea     rdi, [rel q_done]
    xor     esi, esi
    call    pthread_cond_init wrt ..plt
%ifndef FAST_CPU_OFFLOAD
    call    choose_workers
%endif
    xor     ebx, ebx
.spawn:
    cmp     ebx, [rel nworkers]
    jge     .spawned
    lea     r10, [rel worker_arg]
    mov     [r10 + rbx*8], rbx
    lea     r10, [rel worker_arg]
    lea     rdi, [r10 + rbx*8]
    mov     r12, rdi
    sub     rsp, 16
    xor     esi, esi
    lea     rdx, [rel expert_worker]
    mov     rcx, r12
    lea     rdi, [rsp]
    call    pthread_create wrt ..plt
    add     rsp, 16
    test    eax, eax
    jnz     .fail
    inc     ebx
    jmp     .spawn
.spawned:
    mov     byte [rel cpu_ready], 1
    pop     r13
    pop     r12
    pop     rbx
.done:
    ret
.fail:
    mov     byte [rel g_cpu_expert_off], 1
    pop     r13
    pop     r12
    pop     rbx
    ret

; Build the per-layer admit mask from this layer's token counts.
; eax = 1 when admit_mask is ready. Residents are already marked.
fill_layer_admit:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     eax, [rel g_pf_cur_layer]
    mov     ecx, [rel g_exp_local_layers]
    test    ecx, ecx
    jz      .no
    cmp     eax, ecx
    jb      .have_local
    sub     eax, ecx
.have_local:
    cmp     eax, ecx
    jae     .no
    mov     r12d, eax
    mov     r13d, [rel g_cfg_nexp]
    test    r13d, r13d
    jz      .no
    cmp     r13d, 1024
    ja      .no
    mov     ecx, [rel g_exp_local_layers]
    lea     edx, [r12d + 1]
    mov     eax, [rel g_exp_layer_q]
    imul    eax, edx
    cmp     edx, ecx
    jne     .have_hi
    mov     eax, [rel g_exp_swap_base]
    test    eax, eax
    jnz     .have_hi
    mov     eax, [rel g_local_slots]
.have_hi:
    mov     ecx, r12d
    lea     r8, [rel g_layer_cursor]
    sub     eax, [r8 + rcx * 4]
    jns     .have_free
    xor     eax, eax
.have_free:
    mov     r14d, eax
    ; Both halves of this layer share these seats. The scheduler runs the
    ; second half before the next layer, so it hits what this half seats.
    lea     rdi, [rel heat_counts]
    mov     esi, r13d
    mov     rdx, [rel g_exp_dma_base]
    add     rdx, DMA_OFF_PF_IN
    mov     ecx, [rel g_pf_wave_total]
    call    expert_count_routes
    lea     r10, [rel heat_counts]
    lea     r11, [rel admit_mask]
    mov     rdi, r11
    mov     ecx, r13d
    xor     eax, eax
    rep     stosb
    mov     eax, [rel g_pf_cur_layer]
    imul    eax, r13d
    mov     r15d, eax
    mov     rbx, [rel g_exp_key_to_slot]
    xor     ecx, ecx
.res:
    cmp     ecx, r13d
    jge     .rank
    lea     eax, [r15d + ecx]
    cmp     dword [rbx + rax * 4], 0
    jl      .res_next
    mov     dword [r10 + rcx * 4], 0
    mov     byte [r11 + rcx], 1
.res_next:
    inc     ecx
    jmp     .res
.rank:
    lea     rdi, [rel rank_arg]
    lea     rax, [rel heat_counts]
    mov     [rdi], rax
    lea     rax, [rel admit_mask]
    mov     [rdi + 8], rax
    mov     [rdi + 16], r13d
    mov     [rdi + 20], r14d
    call    expert_rank_admit
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Use the same eligibility decision for cache sizing and submission.
expert_cpu_enabled:
    xor     eax, eax
    cmp     byte [rel g_cpu_expert_off], 0
    jne     .out
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .out
    movzx   eax, byte [rel cpu_ready]
.out:
    ret

; Compact GPU tasks and queue rare misses for this device. Lock is the caller's.
expert_cpu_submit:
    call    expert_cpu_enabled
    test    eax, eax
    jz      .skip
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, [rel pf_installed]
    cmp     ebx, 2
    jae     .leave
    mov     eax, [rel g_cfg_topk]
    cmp     eax, MAX_TOPK
    ja      .leave
    mov     ecx, [rel g_cfg_hidden]
    cmp     ecx, MODEL_MAX_HIDDEN
    ja      .leave
    mov     ecx, [rel g_cfg_moe_inter]
    cmp     ecx, MAX_INTER
    ja      .leave
    mov     ecx, [rel g_pf_B]
    cmp     ecx, PF_MAX_B
    ja      .leave
    imul    eax, ecx
    mov     r12d, eax
    test    r12d, r12d
    jz      .leave
    mov     edi, ebx
    mov     esi, r12d
    call    download_views
    sub     rsp, PART_SIZE + 16
    mov     rax, [rel g_exp_dma_base]
    add     rax, DMA_OFF_PF_IN
    mov     [rsp + PART_TASKS], rax
    mov     rax, [rel g_exp_key_to_slot]
    mov     [rsp + PART_KEYS], rax
    mov     rax, [rel g_exp_dma_base]
    add     rax, DMA_OFF_PF_WAVE
    mov     [rsp + PART_GPU], rax
    lea     r10, [rel rare_buf]
    mov     rax, [r10 + rbx*8]
    mov     [rsp + PART_RARE], rax
    mov     eax, [rel g_pf_wave_total]
    mov     [rsp + PART_NTILES], eax
    mov     eax, [rel g_pf_cur_layer]
    mov     [rsp + PART_LAYER], eax
    mov     eax, [rel g_cfg_nexp]
    mov     [rsp + PART_NEXP], eax
    mov     eax, [rel g_rare_cutoff]
%ifndef FAST_CPU_OFFLOAD
    cmp     dword [rel g_pf_B], CPU_SHARE_PROMPT
    jb      .use_cutoff
    mov     eax, CPU_SHARE_TOKENS + 1
.use_cutoff:
%endif
    mov     [rsp + PART_CUTOFF], eax
    mov     dword [rsp + PART_CAP], RARE_CAP
    mov     qword [rsp + PART_ADMIT], 0
    mov     dword [rsp + PART_SHARE], 0
    mov     byte [rel g_exp_quota_armed], 0
    lea     r10, [rel rare_limit]
    mov     dword [r10 + rbx * 4], 0
    lea     r10, [rel rare_resume_tile]
    mov     dword [r10 + rbx * 4], 0
    lea     r10, [rel rare_resume_pos]
    mov     dword [r10 + rbx * 4], 0
    cmp     byte [rel g_exp_per_layer], 0
    je      .part
    call    fill_layer_admit
    test    eax, eax
    jz      .part
    lea     rax, [rel admit_mask]
    mov     [rsp + PART_ADMIT], rax
    cmp     dword [rel g_pf_B], CPU_SHARE_PROMPT
    jb      .part
    mov     dword [rsp + PART_SHARE], 1
.part:
    mov     rdi, rsp
    call    expert_partition
    mov     r13d, [rsp + PART_RARE_N]
    mov     r14d, [rsp + PART_GPU_N]
    cmp     qword [rsp + PART_ADMIT], 0
    je      .legacy
    lea     r10, [rel rare_limit]
    mov     [r10 + rbx * 4], r13d
    lea     r10, [rel rare_ntot]
    mov     [r10 + rbx * 4], r12d
    mov     eax, r14d
    mov     [rel g_pf_wave_total], eax
    mov     rdi, [rel g_exp_dma_base]
    add     rdi, DMA_OFF_PF_IN
    mov     rsi, [rel g_exp_dma_base]
    add     rsi, DMA_OFF_PF_WAVE
    mov     edx, r14d
    inc     edx
    shl     rdx, 4
    call    copy_bytes
    mov     byte [rel g_exp_quota_armed], 1
    mov     ebx, [rel pf_installed]
    lea     r10, [rel rare_limit]
    mov     r13d, [r10 + rbx * 4]
    test    r13d, r13d
    jz      .no_rare
    mov     edi, ebx
    mov     esi, r13d
    lea     r10, [rel rare_ntot]
    mov     edx, [r10 + rbx * 4]
    call    enqueue_rare
    jmp     .no_rare
.legacy:
    test    r13d, r13d
    jz      .no_rare
    mov     edi, ebx
    mov     esi, r13d
    mov     edx, r12d
    call    enqueue_rare
    test    eax, eax
    jz      .no_rare
    mov     eax, r14d
    mov     [rel g_pf_wave_total], eax
    mov     rdi, [rel g_exp_dma_base]
    add     rdi, DMA_OFF_PF_IN
    mov     rsi, [rel g_exp_dma_base]
    add     rsi, DMA_OFF_PF_WAVE
    mov     edx, r14d
    inc     edx
    shl     rdx, 4
    call    copy_bytes
.no_rare:
    add     rsp, PART_SIZE + 16
.leave:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.skip:
    ret

; Drop a queued rare-miss batch. A long prompt keeps those experts on the card.
expert_cpu_idle:
    mov     eax, [rel pf_installed]
    cmp     eax, 2
    jae     .idle_ret
    lea     r10, [rel rare_limit]
    mov     dword [r10 + rax * 4], 0
    lea     r10, [rel rare_resume_tile]
    mov     dword [r10 + rax * 4], 0
    lea     r10, [rel rare_resume_pos]
    mov     dword [r10 + rax * 4], 0
.idle_ret:
    ret

expert_cpu_finish:
    cmp     byte [rel cpu_ready], 0
    je      .skip
    push    rbx
    mov     ebx, [rel pf_installed]
    cmp     ebx, 2
    jae     .out
.drain:
    lea     r10, [rel job_active]
    cmp     byte [r10 + rbx], 0
    je      .more
    mov     edi, ebx
    call    prefill_bind_drop
    lea     rdi, [rel q_mu]
    call    pthread_mutex_lock wrt ..plt
.wait:
    lea     r10, [rel job_open]
    cmp     dword [r10 + rbx*4], 0
    jne     .sleep
    lea     r10, [rel job_left]
    cmp     dword [r10 + rbx*4], 0
    je      .awake
.sleep:
    lea     rdi, [rel q_done]
    lea     rsi, [rel q_mu]
    call    pthread_cond_wait wrt ..plt
    jmp     .wait
.awake:
    lea     rdi, [rel q_mu]
    call    pthread_mutex_unlock wrt ..plt
    mov     edi, ebx
    call    prefill_bind_take
    mov     edi, ebx
    call    upload_outputs
    lea     r10, [rel job_active]
    mov     byte [r10 + rbx], 0
.more:
    lea     r10, [rel rare_resume_tile]
    mov     eax, [r10 + rbx * 4]
    lea     r10, [rel rare_limit]
    cmp     eax, [r10 + rbx * 4]
    jae     .out
    mov     edi, ebx
    mov     esi, [r10 + rbx * 4]
    lea     r10, [rel rare_ntot]
    mov     edx, [r10 + rbx * 4]
    call    enqueue_rare
    test    eax, eax
    jnz     .drain
.out:
    pop     rbx
.skip:
    ret

; edi = worker id pointer
expert_worker:
    mov     rbx, [rdi]
    mov     eax, CPU_SHARE_BATCH * MAX_INTER * 8
    imul    eax, ebx
    add     rax, [rel temp_base]
    mov     r12, rax
    lea     r13, [rax + CPU_SHARE_BATCH * MAX_INTER * 4]
    sub     rsp, TASK_STRIDE + 8
.loop:
    lea     rdi, [rel q_mu]
    call    pthread_mutex_lock wrt ..plt
.wait:
    cmp     dword [rel q_count], 0
    jne     .pop
    lea     rdi, [rel q_work]
    lea     rsi, [rel q_mu]
    call    pthread_cond_wait wrt ..plt
    jmp     .wait
.pop:
    mov     eax, [rel q_head]
    mov     r14, rax
    inc     eax
    cmp     eax, QUEUE_CAP
    jb      .wrapped
    xor     eax, eax
.wrapped:
    mov     [rel q_head], eax
    dec     dword [rel q_count]
    imul    r14, TASK_STRIDE
    lea     rsi, [rel tasks]
    add     rsi, r14
    mov     rdi, rsp
    mov     ecx, TASK_STRIDE / 8
    rep     movsq
    lea     rdi, [rel q_mu]
    call    pthread_mutex_unlock wrt ..plt
    mov     rdi, rsp
    mov     rsi, r12
    mov     rdx, r13
    call    expert_apply
    lea     rdi, [rel q_mu]
    call    pthread_mutex_lock wrt ..plt
    ; pthread_mutex_lock returns its status in eax, not the device index.
    mov     eax, [rsp + TQ_DEV]
    lea     r10, [rel job_left]
    dec     dword [r10 + rax*4]
    jne     .unlock
    lea     r10, [rel job_open]
    cmp     dword [r10 + rax*4], 0
    jne     .unlock
    lea     rdi, [rel q_done]
    call    pthread_cond_broadcast wrt ..plt
.unlock:
    lea     rdi, [rel q_mu]
    call    pthread_mutex_unlock wrt ..plt
    jmp     .loop

; rdi = task, rsi = gate temp, rdx = up temp.
; Up to 8 tokens share one decode of the gate, up, and down weights.
expert_apply:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 160
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15d, [r12 + TQ_N]
    test    r15d, r15d
    jz      .scaled
    xor     ebx, ebx
.gate_ptrs:
    cmp     ebx, r15d
    jge     .gate
    mov     rax, [r12 + TQ_X0 + rbx * 8]
    mov     [rsp + rbx * 8], rax
    mov     rax, rbx
    imul    rax, MAX_INTER * 4
    add     rax, r13
    mov     [rsp + 64 + rbx * 8], rax
    inc     ebx
    jmp     .gate_ptrs
.gate:
    mov     rdi, [r12 + TQ_GUW]
    mov     rsi, [r12 + TQ_GUS]
    mov     rdx, rsp
    lea     rcx, [rsp + 64]
    mov     r8d, [r12 + TQ_INT]
    mov     r9d, [r12 + TQ_HID]
%ifdef FAST_CPU_OFFLOAD
    sub     rsp, 16
    mov     [rsp], r15d
    call    q4_gemm_n_avx2
    add     rsp, 16
%else
    mov     r10d, r15d
    call    q4_gemm_n
%endif
    xor     ebx, ebx
.up_ptrs:
    cmp     ebx, r15d
    jge     .up
    mov     rax, rbx
    imul    rax, MAX_INTER * 4
    add     rax, r14
    mov     [rsp + 64 + rbx * 8], rax
    inc     ebx
    jmp     .up_ptrs
.up:
    mov     rdi, [r12 + TQ_UPW]
    mov     rsi, [r12 + TQ_UPS]
    mov     rdx, rsp
    lea     rcx, [rsp + 64]
    mov     r8d, [r12 + TQ_INT]
    mov     r9d, [r12 + TQ_HID]
%ifdef FAST_CPU_OFFLOAD
    sub     rsp, 16
    mov     [rsp], r15d
    call    q4_gemm_n_avx2
    add     rsp, 16
%else
    mov     r10d, r15d
    call    q4_gemm_n
%endif
    xor     ebx, ebx
.silu_tok:
    cmp     ebx, r15d
    jge     .down_ptrs
    mov     rax, rbx
    imul    rax, MAX_INTER * 4
    lea     r8, [r13 + rax]
    lea     r9, [r14 + rax]
    mov     ecx, [r12 + TQ_INT]
    xor     eax, eax
.silu:
    cmp     eax, ecx
    jge     .silu_next
    mov     [rsp + 128], rax
    mov     [rsp + 136], rcx
    mov     [rsp + 144], r8
    mov     [rsp + 152], r9
    movss   xmm0, [r8 + rax * 4]
    call    expert_silu
    mov     rax, [rsp + 128]
    mov     rcx, [rsp + 136]
    mov     r8, [rsp + 144]
    mov     r9, [rsp + 152]
    mulss   xmm0, [r9 + rax * 4]
    movss   [r8 + rax * 4], xmm0
    inc     eax
    jmp     .silu
.silu_next:
    inc     ebx
    jmp     .silu_tok
.down_ptrs:
    xor     ebx, ebx
.down_one:
    cmp     ebx, r15d
    jge     .down
    mov     rax, rbx
    imul    rax, MAX_INTER * 4
    add     rax, r13
    mov     [rsp + rbx * 8], rax
    mov     rax, [r12 + TQ_OUT0 + rbx * 8]
    mov     [rsp + 64 + rbx * 8], rax
    inc     ebx
    jmp     .down_one
.down:
    mov     rdi, [r12 + TQ_DNW]
    mov     rsi, [r12 + TQ_DNS]
    mov     rdx, rsp
    lea     rcx, [rsp + 64]
    mov     r8d, [r12 + TQ_HID]
    mov     r9d, [r12 + TQ_INT]
%ifdef FAST_CPU_OFFLOAD
    sub     rsp, 16
    mov     [rsp], r15d
    call    q4_gemm_n_avx2
    add     rsp, 16
%else
    mov     r10d, r15d
    call    q4_gemm_n
%endif
    xor     ebx, ebx
.scale_tok:
    cmp     ebx, r15d
    jge     .scaled
    movss   xmm1, [r12 + TQ_W0 + rbx * 4]
    mov     rdi, [r12 + TQ_OUT0 + rbx * 8]
    mov     ecx, [r12 + TQ_HID]
    xor     eax, eax
.scale:
    cmp     eax, ecx
    jge     .scale_next
    movss   xmm0, [rdi + rax * 4]
    mulss   xmm0, xmm1
    movss   [rdi + rax * 4], xmm0
    inc     eax
    jmp     .scale
.scale_next:
    inc     ebx
    jmp     .scale_tok
.scaled:
    add     rsp, 160
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; edi = device, esi = ntot. Downloads token, flat index, weight, and x.
download_views:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12d, esi
    lea     r10, [rel host_tok]
    mov     rdi, [r10 + rbx*8]
    mov     rsi, [rel g_d_pf_moe_tok_idx]
    mov     edx, r12d
    shl     rdx, 2
    call    device_to_host
    lea     r10, [rel host_flat]
    mov     rdi, [r10 + rbx*8]
    mov     rsi, [rel g_d_pf_router]
    mov     edx, r12d
    shl     rdx, 2
    call    device_to_host
    lea     r10, [rel host_w]
    mov     rdi, [r10 + rbx*8]
    mov     rsi, [rel g_d_pf_moe_sorted_w]
    mov     edx, r12d
    shl     rdx, 2
    call    device_to_host
    mov     eax, [rel g_pf_B]
    imul    eax, [rel g_cfg_hidden]
    shl     rax, 2
    lea     r10, [rel host_x]
    mov     rdi, [r10 + rbx*8]
    mov     rsi, [rel g_d_pf_x]
    mov     rdx, rax
    call    device_to_host
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

device_to_host:
    sub     rsp, 8              ; 16B align stack before libcuda / yield calls
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async
    add     rsp, 8
    mov     rdi, [rel g_stream]
    jmp     prefill_yield_sync

; ebx = device, r12d = rare tiles, r13d = ntot. eax = assignments.
count_assignments:
    xor     eax, eax
    xor     ecx, ecx
.ctile:
    cmp     ecx, r12d
    jge     .cdone
    lea     rdx, [rel rare_buf]
    mov     rdx, [rdx + rbx * 8]
    mov     r8, rcx
    shl     r8, 4
    mov     r9d, [rdx + r8 + 20]
    mov     r10d, [rdx + r8 + 24]
    mov     r11d, r9d
    add     r11d, PART_TILE_TOKENS
    cmp     r11d, r10d
    cmova   r11d, r10d
.cas:
    cmp     r9d, r11d
    jge     .cnext
    lea     rdx, [rel host_tok]
    mov     rdx, [rdx + rbx * 8]
    mov     r8d, [rdx + r9 * 4]
    cmp     r8d, [rel g_pf_B]
    jae     .cskip
    lea     rdx, [rel host_flat]
    mov     rdx, [rdx + rbx * 8]
    mov     r8d, [rdx + r9 * 4]
    cmp     r8d, r13d
    jae     .cskip
    inc     eax
    cmp     eax, RARE_CAP
    jae     .cdone
.cskip:
    inc     r9d
    jmp     .cas
.cnext:
    inc     ecx
    jmp     .ctile
.cdone:
    ret

; edi = device, esi = rare tiles, edx = ntot. eax = 1 if queued.
enqueue_rare:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    mov     r12d, esi
    mov     r13d, edx
    call    count_assignments
    test    eax, eax
    jz      .empty
    mov     r14d, eax
    lea     rdi, [rel q_mu]
    call    pthread_mutex_lock wrt ..plt
    lea     r10, [rel job_active]
    cmp     byte [r10 + rbx], 0
    jne     .full
    cmp     dword [rel q_count], QUEUE_CAP
    jae     .full
    lea     r10, [rel job_left]
    mov     dword [r10 + rbx*4], 0
    lea     r10, [rel job_open]
    mov     dword [r10 + rbx*4], 1
    lea     r10, [rel job_nout]
    mov     dword [r10 + rbx*4], 0
    mov     eax, [rel g_cfg_hidden]
    lea     r10, [rel job_hidden]
    mov     [r10 + rbx*4], eax
    lea     r10, [rel rare_resume_tile]
    mov     r14d, [r10 + rbx * 4]
    lea     r10, [rel rare_resume_pos]
    mov     r11d, [r10 + rbx * 4]
.tile:
    cmp     r14d, r12d
    jge     .tiles_done
    lea     r10, [rel rare_buf]
    mov     rax, [r10 + rbx*8]
    mov     rcx, r14
    shl     rcx, 4
    mov     r8d, [rax + rcx + 16]
    mov     r9d, [rax + rcx + 20]
    mov     r15d, [rax + rcx + 24]
    mov     eax, r9d
    add     eax, PART_TILE_TOKENS
    cmp     eax, r15d
    cmova   eax, r15d
    mov     r15d, eax
    test    r11d, r11d
    jz      .assign
    cmp     r11d, r9d
    cmovae  r9d, r11d
.assign:
    cmp     r9d, r15d
    jge     .next_tile
    call    pack_batch
    test    eax, eax
    jz      .assign
    lea     r10, [rel rare_resume_tile]
    mov     [r10 + rbx * 4], r14d
    lea     r10, [rel rare_resume_pos]
    mov     [r10 + rbx * 4], r9d
    jmp     .queued
.next_tile:
    ; Only the first tile can resume mid-group. pack_batch uses r11 as scratch.
    xor     r11d, r11d
    inc     r14d
    jmp     .tile
.tiles_done:
    lea     r10, [rel rare_resume_tile]
    mov     [r10 + rbx * 4], r14d
    lea     r10, [rel rare_resume_pos]
    mov     dword [r10 + rbx * 4], 0
.queued:
    lea     r10, [rel job_open]
    mov     dword [r10 + rbx*4], 0
    lea     r10, [rel job_nout]
    cmp     dword [r10 + rbx*4], 0
    je      .none
    lea     r10, [rel job_active]
    mov     byte [r10 + rbx], 1
    lea     rdi, [rel q_work]
    call    pthread_cond_broadcast wrt ..plt
    lea     r10, [rel job_left]
    cmp     dword [r10 + rbx*4], 0
    jne     .held
    lea     rdi, [rel q_done]
    call    pthread_cond_broadcast wrt ..plt
.held:
    lea     rdi, [rel q_mu]
    call    pthread_mutex_unlock wrt ..plt
    mov     eax, 1
    jmp     .out
.none:
    lea     rdi, [rel q_mu]
    call    pthread_mutex_unlock wrt ..plt
    xor     eax, eax
    jmp     .out
.full:
    lea     rdi, [rel q_mu]
    call    pthread_mutex_unlock wrt ..plt
    xor     eax, eax
    jmp     .out
.empty:
    xor     eax, eax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; r8d = eid, r9d = assignment in/out, r15d = window end, ebx = device.
; r13d = ntot. Queue lock is held. eax = 1 when the caller should resume at r9.
; A batch holds up to 8 tokens and shares one read of this specialist's weights.
pack_batch:
    push    rbp
    mov     rbp, rsp
    sub     rsp, 32
    cmp     r9d, r15d
    jge     .zero
    cmp     dword [rel q_count], QUEUE_CAP
    jae     .stop
    lea     r10, [rel job_nout]
    mov     eax, [r10 + rbx * 4]
    mov     ecx, RARE_CAP
    sub     ecx, eax
    jbe     .stop
    cmp     ecx, CPU_SHARE_BATCH
    jbe     .limited
    mov     ecx, CPU_SHARE_BATCH
.limited:
    mov     [rbp - 4], ecx
    mov     dword [rbp - 8], 0
    mov     eax, [rel q_head]
    add     eax, [rel q_count]
    cmp     eax, QUEUE_CAP
    jb      .idx
    sub     eax, QUEUE_CAP
.idx:
    imul    rax, TASK_STRIDE
    lea     r10, [rel tasks]
    add     r10, rax
.scan:
    mov     eax, [rbp - 8]
    cmp     eax, [rbp - 4]
    jge     .publish
    cmp     r9d, r15d
    jge     .publish
    lea     r11, [rel host_tok]
    mov     r11, [r11 + rbx * 8]
    mov     ecx, [r11 + r9 * 4]
    cmp     ecx, [rel g_pf_B]
    jae     .skip
    lea     r11, [rel host_flat]
    mov     r11, [r11 + rbx * 8]
    mov     edx, [r11 + r9 * 4]
    cmp     edx, r13d
    jae     .skip
    lea     r11, [rel host_w]
    mov     r11, [r11 + rbx * 8]
    mov     eax, [r11 + r9 * 4]
    mov     [rbp - 12], ecx
    mov     [rbp - 16], edx
    mov     [rbp - 20], eax
    mov     eax, [rel g_cfg_hidden]
    imul    eax, [rbp - 12]
    shl     rax, 2
    lea     r11, [rel host_x]
    add     rax, [r11 + rbx * 8]
    mov     ecx, [rbp - 8]
    mov     [r10 + TQ_X0 + rcx * 8], rax
    lea     r11, [rel job_nout]
    mov     eax, [r11 + rbx * 4]
    add     eax, ecx
    imul    eax, [rel g_cfg_hidden]
    shl     rax, 2
    lea     r11, [rel host_out]
    add     rax, [r11 + rbx * 8]
    mov     ecx, [rbp - 8]
    mov     [r10 + TQ_OUT0 + rcx * 8], rax
    mov     eax, [rbp - 20]
    mov     [r10 + TQ_W0 + rcx * 4], eax
    lea     r11, [rel host_slots]
    mov     r11, [r11 + rbx * 8]
    lea     rax, [rel job_nout]
    mov     eax, [rax + rbx * 4]
    add     eax, ecx
    mov     edx, [rbp - 16]
    mov     [r11 + rax * 4], edx
    inc     dword [rbp - 8]
.skip:
    inc     r9d
    jmp     .scan
.publish:
    cmp     dword [rbp - 8], 0
    je      .zero
    mov     rax, [rel g_pf_cur_ld]
    mov     rax, [rax + LD_MOE_GATE_UP_WQ]
    add     rax, [rel g_exp_host_base]
    mov     r11, [rel g_exp_bundle_bytes]
    imul    r11, r8
    add     rax, r11
    mov     [r10 + TQ_GUW], rax
    mov     r11, rax
    add     rax, [rel g_exp_off_gu_ws]
    mov     [r10 + TQ_GUS], rax
    mov     eax, [rel g_cfg_hidden]
    shr     eax, 1
    imul    eax, [rel g_cfg_moe_inter]
    add     rax, r11
    mov     [r10 + TQ_UPW], rax
    mov     eax, [rel g_cfg_hidden]
    shr     eax, 5
    shl     eax, 1
    imul    eax, [rel g_cfg_moe_inter]
    add     rax, [r10 + TQ_GUS]
    mov     [r10 + TQ_UPS], rax
    mov     rax, r11
    add     rax, [rel g_exp_off_dn_wq]
    mov     [r10 + TQ_DNW], rax
    mov     rax, r11
    add     rax, [rel g_exp_off_dn_ws]
    mov     [r10 + TQ_DNS], rax
    mov     eax, [rbp - 8]
    mov     [r10 + TQ_N], eax
    mov     eax, [rel g_cfg_hidden]
    mov     [r10 + TQ_HID], eax
    mov     eax, [rel g_cfg_moe_inter]
    mov     [r10 + TQ_INT], eax
    mov     [r10 + TQ_DEV], ebx
    inc     dword [rel q_count]
    lea     r11, [rel job_left]
    inc     dword [r11 + rbx * 4]
    lea     r11, [rel job_nout]
    mov     eax, [rbp - 8]
    add     [r11 + rbx * 4], eax
.zero:
    xor     eax, eax
    jmp     .leave
.stop:
    mov     eax, 1
.leave:
    mov     rsp, rbp
    pop     rbp
    ret

; edi = device
upload_outputs:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    xor     r12d, r12d
.next:
    lea     r10, [rel job_nout]
    cmp     r12d, [r10 + rbx*4]
    jge     .flush
    lea     r10, [rel host_slots]
    mov     rax, [r10 + rbx*8]
    mov     eax, [rax + r12 * 4]
    lea     r10, [rel job_hidden]
    imul    eax, [r10 + rbx*4]
    shl     rax, 2
    add     rax, [rel g_d_pf_qkv]
    mov     rdi, rax
    mov     eax, r12d
    lea     r10, [rel job_hidden]
    imul    eax, [r10 + rbx*4]
    shl     rax, 2
    lea     r10, [rel host_out]
    add     rax, [r10 + rbx*8]
    mov     rsi, rax
    lea     r10, [rel job_hidden]
    mov     eax, [r10 + rbx*4]
    shl     rax, 2
    mov     rdx, rax
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
    inc     r12d
    jmp     .next
.flush:
    mov     rdi, [rel g_stream]
    call    prefill_yield_sync
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

copy_bytes:
    mov     rcx, rdx
    shr     rcx, 3
    rep     movsq
    ret

choose_workers:
    sub     rsp, 128
    mov     eax, 204
    xor     edi, edi
    mov     esi, 128
    mov     rdx, rsp
    syscall
    xor     ecx, ecx
    xor     edx, edx
    cmp     rax, 0
    jle     .fallback
    cmp     rax, 128
    ja      .fallback
    mov     esi, eax
.bits:
    cmp     edx, esi
    jge     .counted
    movzx   eax, byte [rsp + rdx]
    popcnt  eax, eax
    add     ecx, eax
    inc     edx
    jmp     .bits
.counted:
    cmp     ecx, 2
    jb      .fallback
    cmp     ecx, MAX_WORKERS
    jbe     .store
    mov     ecx, MAX_WORKERS
    jmp     .store
.fallback:
    mov     ecx, 4
.store:
    mov     [rel nworkers], ecx
    add     rsp, 128
    ret

map_host_buffers:
    push    rbx
    mov     edi, PF_MAX_B * MAX_TOPK * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_tok], rax
    mov     edi, PF_MAX_B * MAX_TOPK * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_tok + 8], rax
    mov     edi, PF_MAX_B * MAX_TOPK * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_flat], rax
    mov     edi, PF_MAX_B * MAX_TOPK * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_flat + 8], rax
    mov     edi, PF_MAX_B * MAX_TOPK * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_w], rax
    mov     edi, PF_MAX_B * MAX_TOPK * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_w + 8], rax
    mov     edi, PF_MAX_B * MODEL_MAX_HIDDEN * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_x], rax
    mov     edi, PF_MAX_B * MODEL_MAX_HIDDEN * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_x + 8], rax
    mov     edi, RARE_CAP * MODEL_MAX_HIDDEN * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_out], rax
    mov     edi, RARE_CAP * MODEL_MAX_HIDDEN * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_out + 8], rax
    mov     edi, RARE_CAP * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_slots], rax
    mov     edi, RARE_CAP * 4
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel host_slots + 8], rax
    mov     edi, PF_TASKS_MAX_BYTES
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel rare_buf], rax
    mov     edi, PF_TASKS_MAX_BYTES
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel rare_buf + 8], rax
    mov     edi, MAX_WORKERS * CPU_SHARE_BATCH * MAX_INTER * 8
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel temp_base], rax
    mov     eax, 1
    pop     rbx
    ret
.no:
    xor     eax, eax
    pop     rbx
    ret

calibrate_cutoff:
%ifdef FAST_CPU_OFFLOAD
    sub     rsp, 8              ; 16B align before C call
    mov     rdi, [rel g_exp_bundle_bytes]
    mov     esi, [rel g_cfg_hidden]
    mov     edx, [rel g_cfg_moe_inter]
    mov     ecx, [rel nworkers]
    call    expert_cpu_calibrate_cutoff
    mov     [rel g_rare_cutoff], eax
    add     rsp, 8
    ret
%else
    push    rbx
    push    r12
    mov     eax, [rel g_cfg_hidden]
    test    eax, eax
    jz      .off
    mov     ecx, [rel g_cfg_moe_inter]
    test    ecx, ecx
    jz      .off
    mov     rdi, [rel g_exp_bundle_bytes]
    add     rdi, 4096
    mov     eax, [rel g_cfg_hidden]
    shl     eax, 2
    add     rdi, rax
    mov     eax, [rel g_cfg_moe_inter]
    shl     eax, 3
    add     rdi, rax
    call    sys_mmap_anon
    test    rax, rax
    js      .off
    mov     r12, rax
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, r12
    mov     rcx, r12
    mov     r8d, [rel g_cfg_moe_inter]
    shl     r8d, 1
    mov     r9d, [rel g_cfg_hidden]
    call    sys_clock_ns
    mov     rbx, rax
    mov     edi, 4
.time:
    push    rdi
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, r12
    mov     rcx, r12
    mov     r8d, [rel g_cfg_moe_inter]
    shl     r8d, 1
    mov     r9d, [rel g_cfg_hidden]
    call    q4_gemv
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, r12
    mov     rcx, r12
    mov     r8d, [rel g_cfg_hidden]
    mov     r9d, [rel g_cfg_moe_inter]
    call    q4_gemv
    pop     rdi
    dec     edi
    jnz     .time
    call    sys_clock_ns
    sub     rax, rbx
    shr     rax, 2
    test    rax, rax
    jnz     .nz
    mov     eax, 1
.nz:
    mov     rbx, rax
    mov     rax, [rel g_exp_bundle_bytes]
    imul    rax, LINK_DEN
    xor     edx, edx
    mov     ecx, LINK_NUM
    div     rcx
    xor     edx, edx
    div     rbx
    cmp     rax, 64
    jbe     .store
    mov     eax, 64
.store:
    mov     [rel g_rare_cutoff], eax
    vzeroupper
    pop     r12
    pop     rbx
    ret
.off:
    mov     dword [rel g_rare_cutoff], 0
    pop     r12
    pop     rbx
    ret
%endif
