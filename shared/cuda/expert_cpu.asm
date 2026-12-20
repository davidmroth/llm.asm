; expert_cpu.asm — Run rare Q4 expert misses on AVX2 workers.
; The GPU keeps cache hits and experts whose upload pays for itself.
; Workers share one queue. Each GPU has its own host buffers and leftover count.

bits 64
default rel

%include "engine_state.inc"
%include "expert_dma.inc"
%include "expert_partition.inc"

%define RARE_CAP        1024
%define MAX_TOPK        16
%define MAX_INTER       8192
%define MAX_WORKERS     8
%define TASK_STRIDE     96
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
%define LINK_NUM        254
%define LINK_DEN        10

extern q4_gemv
extern expert_silu
extern expert_partition
extern expert_rank_admit
extern g_exp_per_layer
extern g_exp_quota_armed
extern g_exp_layer_q
extern g_exp_local_layers
extern g_layer_cursor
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
tasks:              resb TASK_STRIDE * RARE_CAP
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
global expert_cpu_submit
global expert_cpu_finish

expert_cpu_init:
    cmp     byte [rel cpu_ready], 0
    jne     .done
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .done
    push    rbx
    push    r12
    push    r13
    call    calibrate_cutoff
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
    call    choose_workers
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
    mov     eax, dword [rel g_local_slots]
.have_hi:
    mov     ecx, r12d
    lea     r8, [rel g_layer_cursor]
    sub     eax, [r8 + rcx * 4]
    jns     .have_free
    xor     eax, eax
.have_free:
    mov     r14d, eax
    lea     r10, [rel heat_counts]
    lea     r11, [rel admit_mask]
    mov     rdi, r10
    xor     eax, eax
    mov     ecx, r13d
    rep     stosd
    mov     rdi, r11
    mov     ecx, r13d
    xor     eax, eax
    rep     stosb
    mov     r15, [rel g_exp_dma_base]
    add     r15, DMA_OFF_PF_IN
    xor     ebx, ebx
.count:
    cmp     ebx, [rel g_pf_wave_total]
    jge     .residents
    mov     eax, ebx
    shl     eax, 4
    mov     ecx, [r15 + rax + 16]
    cmp     ecx, r13d
    jae     .count_next
    mov     edx, [r15 + rax + 24]
    sub     edx, [r15 + rax + 20]
    jle     .count_next
    add     [r10 + rcx * 4], edx
.count_next:
    inc     ebx
    jmp     .count
.residents:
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

; Compact GPU tasks and queue rare misses for this device. Lock is the caller's.
expert_cpu_submit:
    cmp     byte [rel cpu_ready], 0
    je      .skip
    cmp     byte [rel g_cpu_expert_off], 0
    jne     .skip
    cmp     dword [rel g_rare_cutoff], 0
    je      .skip
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .skip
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
    mov     [rsp + PART_CUTOFF], eax
    mov     dword [rsp + PART_CAP], RARE_CAP
    mov     qword [rsp + PART_ADMIT], 0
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
    mov     eax, MAX_INTER * 8
    imul    eax, ebx
    add     rax, [rel temp_base]
    mov     r12, rax
    lea     r13, [rax + MAX_INTER * 4]
    sub     rsp, 104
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
    cmp     eax, RARE_CAP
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
    mov     eax, [rsp + TQ_DEV]
    lea     rdi, [rel q_mu]
    call    pthread_mutex_lock wrt ..plt
    lea     r10, [rel job_left]
    dec     dword [r10 + rax*4]
    lea     r10, [rel job_left]
    cmp     dword [r10 + rax*4], 0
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

; rdi = task, rsi = gate temp, rdx = up temp
expert_apply:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rdi, [r12 + TQ_GUW]
    mov     rsi, [r12 + TQ_GUS]
    mov     rdx, [r12 + TQ_X]
    mov     rcx, r13
    mov     r8d, [r12 + TQ_INT]
    mov     r9d, [r12 + TQ_HID]
    call    q4_gemv
    mov     rdi, [r12 + TQ_UPW]
    mov     rsi, [r12 + TQ_UPS]
    mov     rdx, [r12 + TQ_X]
    mov     rcx, r14
    mov     r8d, [r12 + TQ_INT]
    mov     r9d, [r12 + TQ_HID]
    call    q4_gemv
    mov     ecx, [r12 + TQ_INT]
    xor     ebx, ebx
.silu:
    cmp     ebx, ecx
    jge     .down
    movss   xmm0, [r13 + rbx * 4]
    call    expert_silu
    mulss   xmm0, [r14 + rbx * 4]
    movss   [r13 + rbx * 4], xmm0
    inc     ebx
    jmp     .silu
.down:
    mov     rdi, [r12 + TQ_DNW]
    mov     rsi, [r12 + TQ_DNS]
    mov     rdx, r13
    mov     rcx, [r12 + TQ_OUT]
    mov     r8d, [r12 + TQ_HID]
    mov     r9d, [r12 + TQ_INT]
    call    q4_gemv
    movss   xmm1, [r12 + TQ_W]
    mov     rdi, [r12 + TQ_OUT]
    mov     ecx, [r12 + TQ_HID]
    xor     eax, eax
.scale:
    cmp     eax, ecx
    jge     .scaled
    movss   xmm0, [rdi + rax * 4]
    mulss   xmm0, xmm1
    movss   [rdi + rax * 4], xmm0
    inc     eax
    jmp     .scale
.scaled:
    add     rsp, 8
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
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async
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
    add     r11d, 32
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
    mov     eax, RARE_CAP
    sub     eax, [rel q_count]
    cmp     eax, r14d
    jb      .full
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
    add     eax, 32
    cmp     eax, r15d
    cmova   eax, r15d
    mov     r15d, eax
    test    r11d, r11d
    jz      .assign
    cmp     r11d, r9d
    cmovae  r9d, r11d
    xor     r11d, r11d
.assign:
    cmp     r9d, r15d
    jge     .next_tile
    lea     r10, [rel job_nout]
    mov     eax, [r10 + rbx*4]
    cmp     eax, RARE_CAP
    jb      .push_one
    lea     r10, [rel rare_resume_tile]
    mov     [r10 + rbx * 4], r14d
    lea     r10, [rel rare_resume_pos]
    mov     [r10 + rbx * 4], r9d
    jmp     .queued
.push_one:
    call    push_assignment
    inc     r9d
    jmp     .assign
.next_tile:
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

; r8d = eid, r9d = assignment, ebx = device. Queue lock is held.
push_assignment:
    push    r10
    push    r11
    push    r15
    lea     r10, [rel host_tok]
    mov     rax, [r10 + rbx*8]
    mov     ecx, [rax + r9 * 4]
    cmp     ecx, [rel g_pf_B]
    jae     .drop
    lea     r10, [rel host_flat]
    mov     rax, [r10 + rbx*8]
    mov     r10d, [rax + r9 * 4]
    cmp     r10d, r13d
    jae     .drop
    mov     esi, r10d
    mov     eax, [rel q_head]
    add     eax, [rel q_count]
    cmp     eax, RARE_CAP
    jb      .idx
    sub     eax, RARE_CAP
.idx:
    mov     r11d, eax
    imul    rax, TASK_STRIDE
    lea     rdx, [rel tasks]
    add     rdx, rax
    mov     rax, [rel g_pf_cur_ld]
    mov     rax, [rax + LD_MOE_GATE_UP_WQ]
    add     rax, [rel g_exp_host_base]
    mov     r15, [rel g_exp_bundle_bytes]
    imul    r15, r8
    add     rax, r15
    mov     [rdx + TQ_GUW], rax
    mov     r15, rax
    add     rax, [rel g_exp_off_gu_ws]
    mov     [rdx + TQ_GUS], rax
    mov     eax, [rel g_cfg_hidden]
    shr     eax, 1
    imul    eax, [rel g_cfg_moe_inter]
    add     rax, r15
    mov     [rdx + TQ_UPW], rax
    mov     eax, [rel g_cfg_hidden]
    shr     eax, 5
    shl     eax, 1
    imul    eax, [rel g_cfg_moe_inter]
    add     rax, [rdx + TQ_GUS]
    mov     [rdx + TQ_UPS], rax
    mov     rax, r15
    add     rax, [rel g_exp_off_dn_wq]
    mov     [rdx + TQ_DNW], rax
    mov     rax, r15
    add     rax, [rel g_exp_off_dn_ws]
    mov     [rdx + TQ_DNS], rax
    mov     eax, [rel g_cfg_hidden]
    imul    eax, ecx
    shl     rax, 2
    lea     r10, [rel host_x]
    add     rax, [r10 + rbx*8]
    mov     [rdx + TQ_X], rax
    lea     r10, [rel job_nout]
    mov     eax, [r10 + rbx*4]
    imul    eax, [rel g_cfg_hidden]
    shl     rax, 2
    lea     r10, [rel host_out]
    add     rax, [r10 + rbx*8]
    mov     [rdx + TQ_OUT], rax
    lea     r10, [rel host_w]
    mov     rax, [r10 + rbx*8]
    mov     eax, [rax + r9 * 4]
    mov     [rdx + TQ_W], eax
    mov     eax, [rel g_cfg_hidden]
    mov     [rdx + TQ_HID], eax
    mov     eax, [rel g_cfg_moe_inter]
    mov     [rdx + TQ_INT], eax
    mov     [rdx + TQ_DEV], ebx
    lea     r10, [rel host_slots]
    mov     rax, [r10 + rbx*8]
    lea     r10, [rel job_nout]
    mov     ecx, [r10 + rbx*4]
    mov     [rax + rcx * 4], esi
    inc     ecx
    lea     r10, [rel job_nout]
    mov     [r10 + rbx*4], ecx
    inc     dword [rel q_count]
    lea     r10, [rel job_left]
    inc     dword [r10 + rbx*4]
.drop:
    pop     r15
    pop     r11
    pop     r10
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
    mov     edi, MAX_WORKERS * MAX_INTER * 8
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
