; prefill_bind.asm — One owner at a time for the live GPU globals.
; Prefill yields the owner across a stream sync so the other GPU's thread can launch.

bits 64
default rel

%include "engine_state.inc"

extern pthread_mutex_init
extern pthread_mutex_lock
extern pthread_mutex_unlock
extern pthread_cond_init
extern pthread_cond_wait
extern pthread_cond_broadcast
extern pthread_self
extern cuda_stream_sync
extern cuEventSynchronize
extern memcpy
%ifdef MODEL_DUAL_GPU
extern swap_device
%endif
extern g_pf_cur_ld
extern g_pf_cur_layer
extern g_pf_wave_total
extern g_pf_wave_cursor

%define NT_COPY_MIN_BYTES 65536

section .bss
alignb 8
pf_mutex:       resb 64
pf_cond:        resb 64
pf_owner:       resq 1
global pf_window_ready
; Single producer publishes contiguous windows in chronological order.
pf_window_ready: resd 1
global pf_installed
pf_installed:   resd 1
pf_ready:       resb 1
%ifdef STREAM_STAGING
nt_copy_mode:   resb 1                  ; 0=unchecked, 1=AVX2 NT, 2=memcpy
%endif
global g_pf_pipeline
g_pf_pipeline:  resb 1
global g_pf_force_serial
g_pf_force_serial: resb 1
alignb 8
pf_snap_b:      resd 2
pf_snap_start:  resd 2
pf_snap_layer:  resd 2
pf_snap_total:  resd 2
pf_snap_cursor: resd 2
pf_snap_ld:     resq 2
pf_snap_h:      resq 2
pf_snap_ple:    resq 2

section .text
global prefill_bind_init
global prefill_bind_enter
global prefill_bind_leave
global prefill_bind_drop
global prefill_bind_take
global prefill_yield_sync
global prefill_yield_event
global prefill_yield_memcpy
global prefill_note_swap
global prefill_window_publish
global prefill_window_wait

prefill_note_swap:
    xor     dword [rel pf_installed], 1
    ret

prefill_bind_init:
    cmp     byte [rel pf_ready], 0
    jne     .done
    push    rbx
    lea     rdi, [rel pf_mutex]
    xor     esi, esi
    call    pthread_mutex_init wrt ..plt
    lea     rdi, [rel pf_cond]
    xor     esi, esi
    call    pthread_cond_init wrt ..plt
    mov     byte [rel pf_ready], 1
    pop     rbx
.done:
    ret

; edi = device. Caller holds no lock. Returns holding the lock and the globals.
prefill_bind_enter:
    push    rbx
    mov     ebx, edi
    lea     rdi, [rel pf_mutex]
    call    pthread_mutex_lock wrt ..plt
%ifdef MODEL_DUAL_GPU
.swap:
    cmp     ebx, [rel pf_installed]
    je      .mine
    call    swap_device
    jmp     .swap
%endif
.mine:
    call    pthread_self wrt ..plt
    mov     [rel pf_owner], rax
    pop     rbx
    ret

prefill_bind_leave:
    mov     qword [rel pf_owner], 0
    lea     rdi, [rel pf_mutex]
    jmp     pthread_mutex_unlock wrt ..plt

; Drop the lock if this thread owns it. Scalars are restored by take.
prefill_bind_drop:
    cmp     byte [rel g_pf_pipeline], 0
    je      .idle
    push    rbx
    call    pthread_self wrt ..plt
    cmp     rax, [rel pf_owner]
    jne     .not_owner
    call    snap_save
    mov     qword [rel pf_owner], 0
    lea     rdi, [rel pf_mutex]
    call    pthread_mutex_unlock wrt ..plt
.not_owner:
    pop     rbx
.idle:
    ret

; edi = device. Re-acquire after drop.
prefill_bind_take:
    cmp     byte [rel g_pf_pipeline], 0
    je      .skip
    push    rbx
    mov     ebx, edi
    lea     rdi, [rel pf_mutex]
    call    pthread_mutex_lock wrt ..plt
%ifdef MODEL_DUAL_GPU
.swap:
    cmp     ebx, [rel pf_installed]
    je      .mine
    call    swap_device
    jmp     .swap
%endif
.mine:
    call    pthread_self wrt ..plt
    mov     [rel pf_owner], rax
    mov     edi, ebx
    call    snap_restore
    pop     rbx
.skip:
    ret

; void prefill_yield_sync(CUstream stream)
prefill_yield_sync:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, rdi
    cmp     byte [rel g_pf_pipeline], 0
    je      .plain
    call    pthread_self wrt ..plt
    cmp     rax, [rel pf_owner]
    jne     .plain
    mov     ebx, [rel pf_installed]
    call    prefill_bind_drop
    mov     rdi, r12
    call    cuda_stream_sync
    mov     edi, ebx
    call    prefill_bind_take
    jmp     .out
.plain:
    mov     rdi, r12
    call    cuda_stream_sync
.out:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; int prefill_yield_event(CUevent event)
; Drops pf_mutex while waiting for a CUDA event so the peer GPU thread can
; launch work concurrently during layered or pipelined prefill.
prefill_yield_event:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, rdi
    cmp     byte [rel g_pf_pipeline], 0
    je      .plain
    call    pthread_self wrt ..plt
    cmp     rax, [rel pf_owner]
    jne     .plain
    mov     ebx, [rel pf_installed]
    call    prefill_bind_drop
    mov     rdi, r12
    call    cuEventSynchronize wrt ..plt
    mov     [rsp], eax
    mov     edi, ebx
    call    prefill_bind_take
    mov     eax, [rsp]
    jmp     .out
.plain:
    mov     rdi, r12
    call    cuEventSynchronize wrt ..plt
.out:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

%ifdef STREAM_STAGING
; Detects OS-enabled AVX2 once and caches 1 (supported) or 2 (fallback).
detect_avx2:
    push    rbx
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .no
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    and     ecx, (1 << 27) | (1 << 28)  ; OSXSAVE + AVX
    cmp     ecx, (1 << 27) | (1 << 28)
    jne     .no
    xor     ecx, ecx
    xgetbv
    and     eax, 6                      ; OS saves XMM + YMM state
    cmp     eax, 6
    jne     .no
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    bt      ebx, 5                      ; AVX2
    jnc     .no
    mov     byte [rel nt_copy_mode], 1
    mov     eax, 1
    pop     rbx
    ret
.no:
    mov     byte [rel nt_copy_mode], 2
    mov     eax, 2
    pop     rbx
    ret

; The GPU, not the CPU, consumes these writes. Avoid loading destination
; cache lines just to overwrite them with the next expert.
; rdi = dst, rsi = src, rdx = bytes. Caller keeps 16B stack alignment.
stage_copy_bytes:
    cmp     rdx, NT_COPY_MIN_BYTES
    jb      .fallback
    test    rdi, 31
    jnz     .fallback
    movzx   eax, byte [rel nt_copy_mode]
    test    eax, eax
    jnz     .checked
    push    rdi
    push    rsi
    push    rdx
    call    detect_avx2
    pop     rdx
    pop     rsi
    pop     rdi
.checked:
    cmp     eax, 1
    jne     .fallback
.loop:
    vmovdqu ymm0, [rsi]
    vmovdqu ymm1, [rsi + 32]
    vmovdqu ymm2, [rsi + 64]
    vmovdqu ymm3, [rsi + 96]
    vmovntdq [rdi], ymm0
    vmovntdq [rdi + 32], ymm1
    vmovntdq [rdi + 64], ymm2
    vmovntdq [rdi + 96], ymm3
    add     rsi, 128
    add     rdi, 128
    sub     rdx, 128
    cmp     rdx, 128
    jae     .loop
    vzeroupper
    test    rdx, rdx
    jz      .fence
    sub     rsp, 8
    call    memcpy wrt ..plt
    add     rsp, 8
.fence:
    sfence                              ; order NT writes before DMA HtoD
    ret
.fallback:
    jmp     memcpy wrt ..plt
%else
%define stage_copy_bytes memcpy wrt ..plt
%endif

; void prefill_yield_memcpy(void *dst, const void *src, uint64_t bytes)
; Drops pf_mutex during dual-GPU pipelined prefill so the peer GPU thread can
; launch kernels and stage its own missed experts concurrently.
prefill_yield_memcpy:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    cmp     byte [rel g_pf_pipeline], 0
    je      .plain
    call    pthread_self wrt ..plt
    cmp     rax, [rel pf_owner]
    jne     .plain
    mov     ebx, [rel pf_installed]
    call    prefill_bind_drop
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    call    stage_copy_bytes
    mov     edi, ebx
    call    prefill_bind_take
    jmp     .out
.plain:
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    call    stage_copy_bytes
.out:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

snap_save:
    mov     eax, [rel pf_installed]
    mov     ecx, [rel g_pf_B]
    lea     r10, [rel pf_snap_b]
    mov     [r10 + rax*4], ecx
    mov     ecx, [rel g_pf_start_pos]
    lea     r10, [rel pf_snap_start]
    mov     [r10 + rax*4], ecx
    mov     ecx, [rel g_pf_cur_layer]
    lea     r10, [rel pf_snap_layer]
    mov     [r10 + rax*4], ecx
    mov     ecx, [rel g_pf_wave_total]
    lea     r10, [rel pf_snap_total]
    mov     [r10 + rax*4], ecx
    mov     ecx, [rel g_pf_wave_cursor]
    lea     r10, [rel pf_snap_cursor]
    mov     [r10 + rax*4], ecx
    mov     rcx, [rel g_pf_cur_ld]
    lea     r10, [rel pf_snap_ld]
    mov     [r10 + rax*8], rcx
    mov     rcx, [rel g_d_pf_h]
    lea     r10, [rel pf_snap_h]
    mov     [r10 + rax*8], rcx
    mov     rcx, [rel g_d_pf_ple_emb]
    lea     r10, [rel pf_snap_ple]
    mov     [r10 + rax*8], rcx
    ret

; edi = device
snap_restore:
    mov     eax, edi
    lea     r10, [rel pf_snap_b]
    mov     ecx, [r10 + rax*4]
    mov     [rel g_pf_B], ecx
    lea     r10, [rel pf_snap_start]
    mov     ecx, [r10 + rax*4]
    mov     [rel g_pf_start_pos], ecx
    lea     r10, [rel pf_snap_layer]
    mov     ecx, [r10 + rax*4]
    mov     [rel g_pf_cur_layer], ecx
    lea     r10, [rel pf_snap_total]
    mov     ecx, [r10 + rax*4]
    mov     [rel g_pf_wave_total], ecx
    lea     r10, [rel pf_snap_cursor]
    mov     ecx, [r10 + rax*4]
    mov     [rel g_pf_wave_cursor], ecx
    lea     r10, [rel pf_snap_ld]
    mov     rcx, [r10 + rax*8]
    mov     [rel g_pf_cur_ld], rcx
    lea     r10, [rel pf_snap_h]
    mov     rcx, [r10 + rax*8]
    mov     [rel g_d_pf_h], rcx
    lea     r10, [rel pf_snap_ple]
    mov     rcx, [r10 + rax*8]
    mov     [rel g_d_pf_ple_emb], rcx
    ret

; edi = window. Caller holds the lock and has completed or recorded its fence.
prefill_window_publish:
    inc     edi
    mov     [rel pf_window_ready], edi
    lea     rdi, [rel pf_cond]
    jmp     pthread_cond_broadcast wrt ..plt

; edi = window. Caller holds the lock. Returns holding it on the same device.
; For asynchronous handoffs the consumer must also wait for the recorded event.
prefill_window_wait:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12d, [rel pf_installed]
.wait:
    cmp     [rel pf_window_ready], ebx
    ja      .ready
    call    snap_save
    mov     qword [rel pf_owner], 0
    lea     rdi, [rel pf_cond]
    lea     rsi, [rel pf_mutex]
    call    pthread_cond_wait wrt ..plt
.restore:
%ifdef MODEL_DUAL_GPU
    cmp     r12d, [rel pf_installed]
    je      .mine
    call    swap_device
    jmp     .restore
%endif
.mine:
    call    pthread_self wrt ..plt
    mov     [rel pf_owner], rax
    mov     edi, r12d
    call    snap_restore
    jmp     .wait
.ready:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
