; ============================================================================
; expert_cache.asm — MoE Routed Expert Residency, Host Slab & LRU Cache
;
; Single responsibility:
;   Abstracts where routed MoE expert tensors (gate_up, down) live in memory:
;   - EXPERT_RESIDENT_SLAB (0): All experts permanently resident in g_d_slab
;     (zero extra allocations, zero sync, full CUDA Graph capture).
;   - EXPERT_HOST_CACHED (1): NVMe/RAM mmap-backed EXP_SLAB with a bounded
;     VRAM LRU slot cache, pinned DMA staging ring, async HtoD streaming,
;     and multi-wave batched prefill scheduling.
;   - EXPERT_Q2_RESIDENT (2): GGUF planes in VRAM with local expansion scratch.
; ============================================================================

bits 64
default rel

%define ENGINE_EXP_OWNER 1
%include "engine_state.inc"
%ifdef MOE_ACCOUNT
%include "moe_account.inc"
%endif

extern sys_mmap_anon
extern sys_exit_group
extern write_cstr
extern write_u64

extern cuda_alloc
extern cuda_free
extern cuda_free_bytes
extern cuda_host_register
extern cuda_host_unregister
extern sys_munmap
extern cuda_host_alloc
extern cuda_htod_async
extern memcpy
extern sys_madvise
extern sys_mem_available
extern cuda_dtoh_async
extern cuda_stream_sync
extern cuda_stream_create
extern cuda_check_or_die
extern cuEventCreate
extern cuEventRecord
extern cuEventSynchronize
extern cuStreamWaitEvent
extern prefill_yield_sync
extern prefill_yield_event
extern expert_cpu_init
extern expert_cpu_enabled
extern expert_count_routes
extern expert_accumulate_routes
extern expert_rank_admit

%define EXP_STAGE_RING      16
%define EXP_SWAP_WAVES      2
%define EXP_SWAP_SLOTS      (EXP_SWAP_WAVES * EXP_STAGE_RING)
%define EXP_LONG_PROMPT     1000
%define EXP_MIN_SLOTS       16
%define EXP_HEADROOM_BYTES  (256 * 1024 * 1024)
%define SLOT_NODE_SIZE      16

; Pinned DMA layout:
;   +0      : host_exp_ids       (128 B, u32[32])
;   +128    : host_slot_ids      (128 B, u32[32])
;   +4096   : host_pf_tasks_in   (65536 B)
;   +69632  : host_pf_tasks_wave (65536 B)
;   DMA_HDR_BYTES: host_exp_stage (EXP_STAGE_RING * exp_bundle_bytes)
%include "expert_dma.inc"

section .rodata
err_bad_exp_hdr:    db "[ERR] Invalid host expert bundle metadata", 10, 0
err_exp_mmap:       db "[ERR] Failed to mmap host expert cache metadata", 10, 0
err_exp_wave_cap:   db "[ERR] Expert cache wave exceeds slot capacity", 10, 0
msg_layer_pin:      db "[expert] half-layer pinned upload", 10, 0
msg_mirror:         db "[expert] pinned mirror MiB ", 0
msg_mirror_no:      db "[expert] pinned mirror unavailable", 10, 0
msg_layer_ready:    db "[expert] layer pin MiB ", 0
msg_nl:             db 10, 0
err_no_seat:        db "[ERR] Long prompt has no temporary expert seat", 10, 0
op_copy_event:      db "cuEventCreate", 0
op_copy_record:     db "cuEventRecord", 0
op_copy_wait:       db "cuStreamWaitEvent", 0
op_copy_sync_ev:    db "cuEventSynchronize", 0

section .bss
alignb 8
global g_expert_cache_mode
global g_expert_cache_budget_mb
global g_expert_cache_slots
global g_expert_cache_total
global g_expert_cache_bytes
global g_expert_cache_hits
global g_expert_cache_misses
global g_exp_per_layer
global g_exp_quota_armed
global g_exp_layer_q
global g_exp_local_layers
global g_layer_cursor
global g_exp_swap_base
global g_exp_gpu_keep

g_expert_cache_mode:        resd 1
alignb 8
g_expert_cache_budget_mb:   resq 1
g_expert_cache_total:       resq 1
g_expert_cache_hits:        resq 1
g_expert_cache_misses:      resq 1
g_expert_cache_slots:       resq 1
g_expert_cache_bytes:       resq 1
; Not device-swapped. One pair of pinned half-layers is enough: the two GPUs
; fill a layer only while that GPU is current.
g_exp_pin0:                 resq 1
g_exp_pin1:                 resq 1
g_exp_layer_src:            resq 1
g_exp_half_bytes:           resq 1
g_exp_pin_bytes:            resq 1
g_exp_half_count:           resd 1
g_exp_second_count:         resd 1
g_exp_loaded_layer:         resd 1
g_exp_primed:               resb 1
alignb 8
; Process-lifetime prefix of the expert slab in portable pinned memory.
; Not device-swapped. DMA reads this directly, so prefill skips the bounce.
g_exp_mirror:               resq 1
g_exp_mirror_bytes:         resq 1
; Two layer-sized pins. Layer N is copied while the GPU is still in layer N-1.
g_exp_layer_pin0:           resq 1
g_exp_layer_pin1:           resq 1
g_exp_layer_bytes:          resq 1
g_exp_layer_filled:         resd 2
; Swap only the active pointer, not the counts, when the peer takes a turn.
pair_routes:                resd 2 * MODEL_MAX_EXPERTS
alignb 8
g_cache_stamp:              resq 1
g_exp_pair_routes:          resq 1
global g_local_slots
g_local_slots:              resq 1
global g_exp_host_base
global g_exp_dma_base
global g_exp_key_to_slot
global g_exp_bundle_bytes
global g_exp_off_gu_ws
global g_exp_off_dn_wq
global g_exp_off_dn_ws
g_exp_host_base:            resq 1
g_exp_dma_base:             resq 1
g_exp_key_to_slot:          resq 1
g_slot_nodes:               resq 1
g_lru_head:                 resd 1
g_lru_tail:                 resd 1

g_exp_gu_wq_b:              resq 1
g_exp_gu_ws_b:              resq 1
g_exp_dn_wq_b:              resq 1
g_exp_dn_ws_b:              resq 1
g_exp_bundle_bytes:         resq 1
g_exp_off_gu_ws:            resq 1
g_exp_off_dn_wq:            resq 1
g_exp_off_dn_ws:            resq 1

g_d_cache_gu_wq:            resq 1
g_d_cache_gu_ws:            resq 1
g_d_cache_dn_wq:            resq 1
g_d_cache_dn_ws:            resq 1
g_d_exp_slot_ids:           resq 1
; Per GPU, swapped with the rest of the cache. Strata's per-layer rule:
; layer l owns [l*q, (l+1)*q) and a full layer does not take another's slot.
g_exp_per_layer:            resb 1
g_exp_quota_armed:          resb 1
alignb 4
g_exp_layer_q:              resd 1
g_exp_local_layers:         resd 1
g_layer_cursor:             resd 64
alignb 8
; Copy stream for one device. A long prompt uploads misses here while the
; seated experts' math stays on g_stream. Swapped with the device.
g_exp_copy_stream:          resq 1
g_exp_copy_event:           resq 2
g_exp_bank_event:           resq 2
g_exp_upload_stream:        resq 1
g_exp_swap_base:            resd 1
g_exp_swap_n:               resd 1
g_exp_overlap:              resb 1
g_exp_overlap_phase:        resb 1
g_exp_prev_bank:            resb 1
g_exp_bank_mask:            resb 1
g_exp_miss_waves:           resb 1
g_exp_overlap_pad:          resb 3
; GPU-only prefill: keep this many busy experts per layer at the MRU end.
g_exp_gpu_keep:             resd 1
; The overlap path reuses one host task table. Keep the previous HtoD alive
; until this event says the copy finished.
g_exp_tbl_armed:            resb 1
g_exp_tbl_pad:              resb 3
alignb 8
global g_exp_tbl_event
g_exp_tbl_event:            resq 1
%ifdef STREAM_OVERLAP
%include "expert_stream.inc"
section .bss
%endif
alignb 8
cache_end:
%if ((cache_end - g_cache_stamp) % 8) != 0
%error expert cache device block must swap as whole qwords
%endif
%ifdef MODEL_DUAL_GPU
peer_cache: resb cache_end - g_cache_stamp
%endif

global g_pf_cur_ld
global g_pf_cur_layer
global g_pf_wave_total
global g_pf_wave_cursor
g_pf_cur_ld:                resq 1
g_pf_cur_layer:             resd 1
g_pf_wave_total:            resd 1
g_pf_wave_cursor:           resd 1
g_pf_wave_pad:              resd 1

section .text
%ifdef MODEL_Q2_GGUF
%include "q2_gguf.inc"
%endif
%ifdef MODEL_DUAL_GPU
global swap_expert_cache
swap_expert_cache:
    SWAP_DEVICE_BLOCK g_cache_stamp, cache_end, peer_cache
    ret
%endif
global expert_cache_init
global expert_cache_release
global expert_cache_gate_up_ptrs
global expert_cache_down_ptrs
global expert_cache_prepare_decode
global expert_cache_prepare_host_ids
global expert_cache_begin_prefill
global expert_cache_rewind_prefill
global expert_cache_next_prefill_wave
global expert_cache_arm_overlap

; ----------------------------------------------------------------------------
; void expert_cache_init(const void *model_hdr)
; A GGUF override bypasses the base model's host LRU.
; ----------------------------------------------------------------------------
expert_cache_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16             ; 5*8 + 8 + 16 = 64 (16B aligned)

    mov     r12, rdi            ; model_hdr
    mov     qword [rel g_expert_cache_hits], 0
    mov     qword [rel g_expert_cache_misses], 0
    mov     qword [rel g_expert_cache_total], 0
%ifdef MODEL_Q2_GGUF
    cmp     qword [rel g_q2_path], 0
    je      .base
    mov     dword [rel g_expert_cache_mode], EXPERT_Q2_RESIDENT
    call    q2_load
    jmp     .ret
.base:
%endif

    test    dword [r12 + Q4H_FLAGS], Q4F_HOST_EXPERTS
    jnz     .host_mode
    mov     dword [rel g_expert_cache_mode], EXPERT_RESIDENT_SLAB
    jmp     .ret

.host_mode:
    mov     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED

    ; Compute per-expert bundle slice sizes and validate against header
    mov     eax, [rel g_cfg_hidden]
    mov     ecx, [rel g_cfg_moe_inter]

    mov     edx, eax
    shr     edx, 1
    lea     esi, [ecx * 2]
    imul    rdx, rsi
    mov     [rel g_exp_gu_wq_b], rdx

    mov     esi, eax
    shr     esi, 5
    shl     esi, 1
    lea     edi, [ecx * 2]
    imul    rsi, rdi
    mov     [rel g_exp_gu_ws_b], rsi

    mov     r8d, ecx
    shr     r8d, 1
    imul    r8, rax
    mov     [rel g_exp_dn_wq_b], r8

    mov     r9d, ecx
    shr     r9d, 5
    shl     r9d, 1
    imul    r9, rax
    mov     [rel g_exp_dn_ws_b], r9

    mov     [rel g_exp_off_gu_ws], rdx
    add     rdx, rsi
    mov     [rel g_exp_off_dn_wq], rdx
    add     rdx, r8
    mov     [rel g_exp_off_dn_ws], rdx
    add     rdx, r9
    mov     [rel g_exp_bundle_bytes], rdx ; rdx = exp_bundle_bytes

    test    rdx, rdx
    jz      .err_hdr
    cmp     rdx, [r12 + Q4H_EXP_BUNDLE_BYTES]
    jne     .err_hdr
    mov     rax, [r12 + Q4H_OFF_EXP_SLAB]
    test    rax, rax
    jz      .err_hdr
    add     rax, r12
    mov     [rel g_exp_host_base], rax

    mov     eax, [rel g_cfg_nlayers]
    imul    eax, [rel g_cfg_nexp]
    mov     [rel g_expert_cache_total], rax
    mov     r13, rax            ; r13 = total_experts
%ifdef MODEL_DUAL_GPU
    extern g_dual_gpu
    cmp     byte [rel g_dual_gpu], 0
    je      .budget
    mov     r13d, [rel g_cfg_nlayers]
    cmp     qword [rel g_expert_cache_slots], 0
    je      .first_half
    inc     r13d
.first_half:
    shr     r13d, 1
    imul    r13d, [rel g_cfg_nexp]
.budget:
%endif

    ; Determine cache slot count from --expert-cache-mb or free VRAM
    mov     rax, [rel g_expert_cache_budget_mb]
    test    rax, rax
    jz      .auto_budget
    shl     rax, 20
    jmp     .calc_slots
.auto_budget:
    call    cuda_free_bytes
    mov     rcx, EXP_HEADROOM_BYTES
    cmp     rax, rcx
    jbe     .zero_budget
    sub     rax, rcx
    jmp     .calc_slots
.zero_budget:
    xor     eax, eax
.calc_slots:
    xor     edx, edx
    div     qword [rel g_exp_bundle_bytes]
    mov     ecx, [rel g_cfg_topk]
    cmp     ecx, EXP_MIN_SLOTS
    mov     esi, EXP_MIN_SLOTS
    cmovb   ecx, esi
    cmp     rax, rcx
    cmovb   rax, rcx
    cmp     rax, r13
    cmova   rax, r13
    mov     r14, rax            ; r14 = N_slots
    ; Spare seats come out of the free-VRAM headroom, so each layer keeps
    ; the same number of sticky seats as the run that scored 629 tok/s.
    cmp     qword [rel g_expert_cache_budget_mb], 0
    jne     .store_slots
    cmp     r14, EXP_SWAP_SLOTS + EXP_MIN_SLOTS
    jb      .store_slots
    add     r14, EXP_SWAP_SLOTS
.store_slots:
    mov     [rel g_local_slots], r14
    add     [rel g_expert_cache_slots], r14
    mov     rax, r14
    imul    rax, [rel g_exp_bundle_bytes]
    add     [rel g_expert_cache_bytes], rax

    ; Allocate device cache slabs & decode slot ID buffer
    mov     rdi, [rel g_exp_gu_wq_b]
    imul    rdi, r14
    call    cuda_alloc
    mov     [rel g_d_cache_gu_wq], rax

    mov     rdi, [rel g_exp_gu_ws_b]
    imul    rdi, r14
    call    cuda_alloc
    mov     [rel g_d_cache_gu_ws], rax

    mov     rdi, [rel g_exp_dn_wq_b]
    imul    rdi, r14
    call    cuda_alloc
    mov     [rel g_d_cache_dn_wq], rax

    mov     rdi, [rel g_exp_dn_ws_b]
    imul    rdi, r14
    call    cuda_alloc
    mov     [rel g_d_cache_dn_ws], rax

    mov     edi, 128
    call    cuda_alloc
    mov     [rel g_d_exp_slot_ids], rax

    ; Map & fill (layer, eid) -> slot table with -1
    mov     r13, [rel g_expert_cache_total]
    lea     rdi, [r13 * 4 + 4095]
    and     rdi, -4096
    call    sys_mmap_anon
    test    rax, rax
    js      .err_mmap
    mov     [rel g_exp_key_to_slot], rax
    mov     rdi, rax
    mov     rcx, r13
    mov     eax, 0xFFFFFFFF
    rep     stosd

    ; Map & initialize doubly-linked LRU node table (0..N_slots-1)
    mov     rdi, r14
    shl     rdi, 4
    add     rdi, 4095
    and     rdi, -4096
    call    sys_mmap_anon
    test    rax, rax
    js      .err_mmap
    mov     [rel g_slot_nodes], rax

    xor     ecx, ecx
.init_nodes:
    cmp     rcx, r14
    jge     .nodes_done
    mov     rdx, rcx
    shl     rdx, 4
    mov     dword [rax + rdx + 0], -1
    lea     esi, [ecx - 1]
    mov     [rax + rdx + 4], esi
    lea     esi, [ecx + 1]
    cmp     rsi, r14
    jb      .next_ok
    mov     esi, -1
.next_ok:
    mov     [rax + rdx + 8], esi
    mov     dword [rax + rdx + 12], 0
    inc     ecx
    jmp     .init_nodes
.nodes_done:
    mov     dword [rel g_lru_head], 0
    lea     eax, [r14d - 1]
    mov     [rel g_lru_tail], eax
    mov     dword [rel g_cache_stamp], 1

    ; Map & pin host DMA header + staging ring
    mov     rax, [rel g_exp_bundle_bytes]
    imul    rax, EXP_STAGE_RING
    add     rax, DMA_HDR_BYTES + 4095
    and     rax, -4096
    mov     r15, rax
    mov     rdi, rax
    call    sys_mmap_anon
    test    rax, rax
    js      .err_mmap
    mov     [rel g_exp_dma_base], rax
    mov     rdi, rax
    mov     rsi, r15
    call    cuda_host_register

.ret:
    call    expert_cpu_init
    call    expert_cache_arm_layers
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.err_hdr:
    mov     edi, 2
    lea     rsi, [rel err_bad_exp_hdr]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.err_mmap:
    mov     edi, 2
    lea     rsi, [rel err_exp_mmap]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

; void expert_cache_release(void)
; Frees the current GPU's host-cached slabs and pinned staging so the
; prefill scratch can be resized. Copy streams stay allocated.
expert_cache_release:
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .done
    push    rbx
    mov     rdi, [rel g_d_cache_gu_wq]
    call    .free_device
    mov     rdi, [rel g_d_cache_gu_ws]
    call    .free_device
    mov     rdi, [rel g_d_cache_dn_wq]
    call    .free_device
    mov     rdi, [rel g_d_cache_dn_ws]
    call    .free_device
    mov     rdi, [rel g_d_exp_slot_ids]
    call    .free_device
    mov     rdi, [rel g_exp_key_to_slot]
    mov     rsi, [rel g_expert_cache_total]
    shl     rsi, 2
    call    .unmap_host
    mov     rdi, [rel g_slot_nodes]
    mov     rsi, [rel g_local_slots]
    shl     rsi, 4
    call    .unmap_host
    mov     rdi, [rel g_exp_dma_base]
    test    rdi, rdi
    jz      .cleared
    call    cuda_host_unregister
    mov     rax, [rel g_exp_bundle_bytes]
    imul    rax, EXP_STAGE_RING
    add     rax, DMA_HDR_BYTES + 4095
    and     rax, -4096
    mov     rdi, [rel g_exp_dma_base]
    mov     rsi, rax
    call    sys_munmap
.cleared:
    xor     eax, eax
    mov     [rel g_d_cache_gu_wq], rax
    mov     [rel g_d_cache_gu_ws], rax
    mov     [rel g_d_cache_dn_wq], rax
    mov     [rel g_d_cache_dn_ws], rax
    mov     [rel g_d_exp_slot_ids], rax
    mov     [rel g_exp_key_to_slot], rax
    mov     [rel g_slot_nodes], rax
    mov     [rel g_exp_dma_base], rax
    pop     rbx
.done:
    ret
.free_device:
    test    rdi, rdi
    jz      .free_done
    ; Nested calls need a 16-byte aligned stack for the CUDA driver.
    sub     rsp, 8
    call    cuda_free
    add     rsp, 8
.free_done:
    ret
.unmap_host:
    test    rdi, rdi
    jz      .unmap_done
    add     rsi, 4095
    and     rsi, -4096
    call    sys_munmap
.unmap_done:
    ret

; ----------------------------------------------------------------------------
; void expert_cache_gate_up_ptrs(const LayerDesc *ld)
; Input : rdi = host pointer to LayerDesc
; Output: rax = CUdeviceptr gate_up_wq, rcx = CUdeviceptr gate_up_ws
; Preserves all callee-saved registers and r8..r11, rdx, rsi.
; ----------------------------------------------------------------------------
expert_cache_gate_up_ptrs:
    cmp     dword [rel g_expert_cache_mode], EXPERT_RESIDENT_SLAB
    jne     .cached
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [rdi + LD_MOE_GATE_UP_WQ]
    add     rcx, [rdi + LD_MOE_GATE_UP_WS]
    ret
.cached:
    mov     rax, [rel g_d_cache_gu_wq]
    mov     rcx, [rel g_d_cache_gu_ws]
    ret

; ----------------------------------------------------------------------------
; void expert_cache_down_ptrs(const LayerDesc *ld)
; Input : rdi = host pointer to LayerDesc
; Output: rax = CUdeviceptr down_wq, rcx = CUdeviceptr down_ws
; Preserves all callee-saved registers and r8..r11, rdx, rsi.
; ----------------------------------------------------------------------------
expert_cache_down_ptrs:
    cmp     dword [rel g_expert_cache_mode], EXPERT_RESIDENT_SLAB
    jne     .cached
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [rdi + LD_MOE_DOWN_WQ]
    add     rcx, [rdi + LD_MOE_DOWN_WS]
    ret
.cached:
    mov     rax, [rel g_d_cache_dn_wq]
    mov     rcx, [rel g_d_cache_dn_ws]
    ret

; ----------------------------------------------------------------------------
; Helper: advance_cache_stamp(void) — advances wave/step pin stamp safely
; ----------------------------------------------------------------------------
advance_cache_stamp:
    mov     eax, [rel g_cache_stamp]
    inc     eax
    jz      .wrap
    mov     [rel g_cache_stamp], eax
    ret
.wrap:
    mov     rdx, [rel g_slot_nodes]
    mov     rcx, [rel g_local_slots]
    xor     r8d, r8d
.clr:
    cmp     r8, rcx
    jae     .done
    mov     rax, r8
    shl     rax, 4
    mov     dword [rdx + rax + 12], 0
    inc     r8
    jmp     .clr
.done:
    mov     dword [rel g_cache_stamp], 1
    ret

; ----------------------------------------------------------------------------
; Helper: lru_move_to_head(edi = slot) — O(1) splice to MRU head
; Clobbers: rax, rcx, rdx, r8, r9
; ----------------------------------------------------------------------------
lru_move_to_head:
    mov     r8d, [rel g_lru_head]
    cmp     edi, r8d
    je      .done
    mov     rcx, [rel g_slot_nodes]
    mov     eax, edi
    shl     rax, 4
    add     rax, rcx            ; rax = &nodes[slot]

    mov     edx, [rax + 4]      ; prev (non-negative since slot != head)
    mov     r9d, [rax + 8]      ; next

    mov     r10d, edx
    shl     r10, 4
    mov     [rcx + r10 + 8], r9d ; nodes[prev].next = next

    test    r9d, r9d
    js      .was_tail
    shl     r9, 4
    mov     [rcx + r9 + 4], edx ; nodes[next].prev = prev
    jmp     .link_head
.was_tail:
    mov     [rel g_lru_tail], edx
.link_head:
    mov     r9d, r8d
    shl     r9, 4
    mov     [rcx + r9 + 4], edi ; nodes[old_head].prev = slot
    mov     dword [rax + 4], -1
    mov     [rax + 8], r8d
    mov     [rel g_lru_head], edi
.done:
    ret

; Demote only after resolving the entire layer. The mapping remains valid
; until eviction, so decode can promote a cold expert without a new upload.
lru_demote:
    cmp     edi, [rel g_lru_tail]
    je      .done
    ; Reuse the existing splice, then rotate the head to the tail.
    call    lru_move_to_head
    mov     rcx, [rel g_slot_nodes]
    mov     eax, edi
    shl     rax, 4
    mov     edx, [rcx + rax + 8]
    mov     [rel g_lru_head], edx
    shl     rdx, 4
    mov     dword [rcx + rdx + 4], -1
    mov     edx, [rel g_lru_tail]
    mov     [rcx + rax + 4], edx
    mov     dword [rcx + rax + 8], -1
    shl     rdx, 4
    mov     [rcx + rdx + 8], edi
    mov     [rel g_lru_tail], edi
.done:
    ret

; ----------------------------------------------------------------------------
; Helper: lru_acquire_victim(void) -> eax = unpinned victim slot
; Dense prefill scans all layers cyclically. Once full, recycle the previous
; layer's slots first rather than evicting the next chunk's earliest layers.
; ----------------------------------------------------------------------------
lru_acquire_victim:
    sub     rsp, 8              ; 16B aligned if err prints
    mov     rcx, [rel g_slot_nodes]
    mov     edx, [rel g_cache_stamp]
    mov     eax, [rel g_lru_tail]
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_dual_gpu], 0
    je      .scan
    ; The GPU-only partition already isolates one-use misses. Replace the
    ; least recent persistent slot instead of evicting the last hot layer.
    cmp     dword [rel g_exp_gpu_keep], 0
    jne     .scan
    cmp     qword [rel g_pf_cur_ld], 0
    je      .scan
    mov     r8, rax
    shl     r8, 4
    cmp     dword [rcx + r8], -1
    je      .scan
    mov     eax, [rel g_lru_head]
.recent:
    test    eax, eax
    js      .full
    mov     r8, rax
    shl     r8, 4
    cmp     [rcx + r8 + 12], edx
    jne     .found
    mov     eax, [rcx + r8 + 8]
    jmp     .recent
%endif
.scan:
    test    eax, eax
    js      .full
    mov     r8, rax
    shl     r8, 4
    cmp     [rcx + r8 + 12], edx
    jne     .found
    mov     eax, [rcx + r8 + 4]
    jmp     .scan
.found:
    mov     r9d, [rcx + r8 + 0] ; old_key
    test    r9d, r9d
    js      .ret
    mov     r10, [rel g_exp_key_to_slot]
    mov     dword [r10 + r9 * 4], -1
.ret:
    add     rsp, 8
    ret
.full:
    mov     edi, 2
    lea     rsi, [rel err_exp_wave_cap]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

; ----------------------------------------------------------------------------
; rax = mmap address of one expert bundle. Returns that address, or the same
; bytes in the pinned mirror when the whole bundle was copied there.
; Preserves every register except rax and r11.
; ----------------------------------------------------------------------------
global expert_mirror_ptr
expert_mirror_ptr:
    cmp     qword [rel g_exp_mirror], 0
    jz      .out
    mov     r11, rax
    sub     r11, [rel g_exp_host_base]
    jc      .out
    add     r11, [rel g_exp_bundle_bytes]
    jc      .out
    cmp     r11, [rel g_exp_mirror_bytes]
    ja      .out
    sub     r11, [rel g_exp_bundle_bytes]
    mov     rax, [rel g_exp_mirror]
    add     rax, r11
.out:
    ret

; ----------------------------------------------------------------------------
; Drop whole pages inside [rdi, rdi+rsi) so the file cache does not keep a
; second copy of bytes that now live in the mirror.
; ----------------------------------------------------------------------------
expert_drop_cached_pages:
    mov     rax, rdi
    add     rax, 4095
    and     rax, -4096
    lea     rcx, [rdi + rsi]
    and     rcx, -4096
    cmp     rcx, rax
    jbe     .out
    mov     rdi, rax
    mov     rsi, rcx
    sub     rsi, rax
    mov     edx, MADV_DONTNEED
    sub     rsp, 8
    call    sys_madvise
    add     rsp, 8
.out:
    ret

; Copy the mirrored prefix in 64 MiB pieces, releasing each source piece.
expert_mirror_fill:
    push    rbx
    push    r12
    sub     rsp, 8
    xor     ebx, ebx
.chunk:
    cmp     rbx, [rel g_exp_mirror_bytes]
    jae     .done
    mov     r12, [rel g_exp_mirror_bytes]
    sub     r12, rbx
    mov     rax, 64 * 1024 * 1024
    cmp     r12, rax
    cmova   r12, rax
    mov     rdi, [rel g_exp_mirror]
    add     rdi, rbx
    mov     rsi, [rel g_exp_host_base]
    add     rsi, rbx
    mov     rdx, r12
    call    memcpy
    mov     rdi, [rel g_exp_host_base]
    add     rdi, rbx
    mov     rsi, r12
    call    expert_drop_cached_pages
    add     rbx, r12
    jmp     .chunk
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; Largest bundle-aligned prefix that still leaves 8 GiB of RAM unlocked.
; rdi = model header. rax = byte count, or 0.
expert_mirror_budget:
    push    rbx
    mov     rbx, [rdi + Q4H_EXP_SLAB_BYTES]
    test    rbx, rbx
    jz      .none
    call    sys_mem_available
    mov     rcx, 0x200000000          ; leave 8 GiB unlocked
    cmp     rax, rcx
    jbe     .none
    sub     rax, rcx
    cmp     rax, rbx
    cmova   rax, rbx
    xor     edx, edx
    div     qword [rel g_exp_bundle_bytes]
    imul    rax, [rel g_exp_bundle_bytes]
    test    rax, rax
    jz      .none
    pop     rbx
    ret
.none:
    xor     eax, eax
    pop     rbx
    ret

; Allocate the mirror once. A later device init sees g_exp_mirror and returns.
; rdi = model header.
expert_mirror_slab:
    push    rbx
    push    r12
    sub     rsp, 8
    cmp     qword [rel g_exp_mirror], 0
    jne     .leave
    mov     r12, rdi
    call    expert_mirror_budget
    mov     rbx, rax
    test    rbx, rbx
    jz      .unavailable
.alloc:
    mov     rdi, rbx
    call    cuda_host_alloc
    test    rax, rax
    jnz     .ready
    mov     rax, 0x100000000          ; step down by 4 GiB
    cmp     rbx, rax
    jbe     .unavailable
    sub     rbx, rax
    xor     edx, edx
    mov     rax, rbx
    div     qword [rel g_exp_bundle_bytes]
    imul    rax, [rel g_exp_bundle_bytes]
    mov     rbx, rax
    cmp     rbx, [rel g_exp_bundle_bytes]
    jb      .unavailable
    jmp     .alloc
.ready:
    mov     [rel g_exp_mirror], rax
    mov     [rel g_exp_mirror_bytes], rbx
    mov     edi, 2
    lea     rsi, [rel msg_mirror]
    call    write_cstr
    mov     edi, 2
    mov     rsi, rbx
    shr     rsi, 20
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr
    call    expert_mirror_fill
    jmp     .leave
.unavailable:
    mov     edi, 2
    lea     rsi, [rel msg_mirror_no]
    call    write_cstr
.leave:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void expert_dma_bundle(edi = slot, rsi = pinned source)
; Four async copies of one expert. The source must stay pinned until the
; stream finishes this wave.
; ----------------------------------------------------------------------------
expert_dma_bundle:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, [rel g_exp_upload_stream]
    test    r13, r13
    jnz     .use_upload
    mov     r13, [rel g_stream]
.use_upload:

    mov     rdx, [rel g_exp_gu_wq_b]
    mov     rdi, rbx
    imul    rdi, rdx
    add     rdi, [rel g_d_cache_gu_wq]
    mov     rsi, r12
    mov     rcx, r13
    call    cuda_htod_async

    mov     rdx, [rel g_exp_gu_ws_b]
    mov     rdi, rbx
    imul    rdi, rdx
    add     rdi, [rel g_d_cache_gu_ws]
    mov     rsi, r12
    add     rsi, [rel g_exp_off_gu_ws]
    mov     rcx, r13
    call    cuda_htod_async

    mov     rdx, [rel g_exp_dn_wq_b]
    mov     rdi, rbx
    imul    rdi, rdx
    add     rdi, [rel g_d_cache_dn_wq]
    mov     rsi, r12
    add     rsi, [rel g_exp_off_dn_wq]
    mov     rcx, r13
    call    cuda_htod_async

    mov     rdx, [rel g_exp_dn_ws_b]
    mov     rdi, rbx
    imul    rdi, rdx
    add     rdi, [rel g_d_cache_dn_ws]
    mov     rsi, r12
    add     rsi, [rel g_exp_off_dn_ws]
    mov     rcx, r13
    call    cuda_htod_async

    pop     r13
    pop     r12
    pop     rbx
    ret

; Two portable pins, each one expert layer. A failed alloc leaves the bounce path.
expert_alloc_layer_pins:
    cmp     qword [rel g_exp_layer_pin0], 0
    jne     .ret
    mov     eax, [rel g_cfg_nexp]
    test    eax, eax
    jz      .ret
    imul    rax, [rel g_exp_bundle_bytes]
    test    rax, rax
    jz      .ret
    mov     [rel g_exp_layer_bytes], rax
    push    rbx
    mov     rbx, rax
    mov     rdi, rbx
    call    cuda_host_alloc
    test    rax, rax
    jz      .fail
    mov     [rel g_exp_layer_pin0], rax
    mov     rdi, rbx
    call    cuda_host_alloc
    test    rax, rax
    jz      .fail
    mov     [rel g_exp_layer_pin1], rax
    mov     dword [rel g_exp_layer_filled], -1
    mov     dword [rel g_exp_layer_filled + 4], -1
    mov     edi, 2
    lea     rsi, [rel msg_layer_ready]
    call    write_cstr
    mov     edi, 2
    mov     rsi, rbx
    shl     rsi, 1
    shr     rsi, 20
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr
    pop     rbx
    ret
.fail:
    pop     rbx
.ret:
    ret

; edi = layer. Copy that layer into pin[layer & 1] unless it is already there.
; The other pin is the one the GPU may still be reading.
global expert_fill_layer_pin
expert_fill_layer_pin:
    cmp     qword [rel g_exp_layer_pin0], 0
    jz      .ret
    cmp     qword [rel g_exp_layer_pin1], 0
    jz      .ret
    mov     eax, [rel g_cfg_nlayers]
    cmp     edi, eax
    jae     .ret
    mov     ecx, edi
    and     ecx, 1
    lea     r11, [rel g_exp_layer_filled]
    cmp     edi, [r11 + rcx * 4]
    je      .ret
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12d, ecx
    mov     eax, ebx
    imul    rax, [rel g_exp_layer_bytes]
    mov     rsi, [rel g_exp_host_base]
    add     rsi, rax
    lea     r11, [rel g_exp_layer_pin0]
    mov     rdi, [r11 + r12 * 8]
    mov     rdx, [rel g_exp_layer_bytes]
    call    memcpy
    lea     r11, [rel g_exp_layer_filled]
    mov     [r11 + r12 * 4], ebx
    add     rsp, 8
    pop     r12
    pop     rbx
.ret:
    ret

; rdi = mmap bundle address. rax = address in the layer pin, or 0.
; The whole bundle must sit in the pin that expert_fill_layer_pin prepared.
expert_layer_source:
    xor     eax, eax
    cmp     qword [rel g_exp_layer_pin0], 0
    jz      .out
    cmp     qword [rel g_exp_layer_pin1], 0
    jz      .out
    mov     rax, rdi
    sub     rax, [rel g_exp_host_base]
    jc      .none
    mov     rcx, [rel g_exp_layer_bytes]
    test    rcx, rcx
    jz      .none
    xor     edx, edx
    div     rcx
    cmp     eax, [rel g_cfg_nlayers]
    jae     .none
    mov     r11, rdx
    add     r11, [rel g_exp_bundle_bytes]
    cmp     r11, rcx
    ja      .none
    mov     ecx, eax
    and     ecx, 1
    lea     r11, [rel g_exp_layer_filled]
    cmp     eax, [r11 + rcx * 4]
    jne     .none
    mov     r11, rdx
    lea     rdx, [rel g_exp_layer_pin0]
    mov     rax, [rdx + rcx * 8]
    add     rax, r11
    ret
.none:
    xor     eax, eax
.out:
    ret

; ----------------------------------------------------------------------------
; Helper: expert_stage_and_upload(edi = slot, rsi = host_bundle, edx = stage_idx)
; Returns: eax = next_stage_idx
; Copies one missed bundle into the staging ring, then DMA's it. A pinned
; whole-slab mirror and a full-layer prefetch were both slower on this host:
; the slab does not fit in RAM, so the extra copy pushes the tail out to disk.
; ----------------------------------------------------------------------------
expert_stage_and_upload:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                 ; 5*8 + 8 = 48 (16B aligned)

    mov     ebx, edi            ; slot
    mov     r12, rsi            ; host_bundle
    mov     r13d, edx           ; stage_idx
    mov     r15, [rel g_exp_upload_stream]
    test    r15, r15
    jnz     .ring
    mov     r15, [rel g_stream]

.ring:
%ifdef STREAM_OVERLAP
    cmp     dword [rel g_exp_gpu_keep], 0
    je      .plain_ring
    cmp     qword [rel g_exp_upload_stream], 0
    je      .plain_ring
    call    stream_ring_slot
    jmp     .stage_index
.plain_ring:
%endif
    cmp     r13d, EXP_STAGE_RING
    jb      .copy_stage
    mov     rdi, r15
    call    prefill_yield_sync
    xor     r13d, r13d

.copy_stage:
    mov     r10d, r13d
.stage_index:
    mov     rax, [rel g_exp_bundle_bytes]
    imul    rax, r10
    add     rax, DMA_HDR_BYTES
    add     rax, [rel g_exp_dma_base]
    mov     r14, rax            ; pinned stage buffer

%ifdef MOE_ACCOUNT
    call    moe_stage_begin
%endif
    mov     rdi, r14
    mov     rsi, r12
    mov     rcx, [rel g_exp_bundle_bytes]
    shr     rcx, 3
    rep     movsq

%ifdef MOE_ACCOUNT
    mov     rdi, [rel g_exp_bundle_bytes]
    call    moe_stage_end
    mov     rdi, r15
    mov     esi, MoeCard.upload_ns
    call    moe_gpu_start
%endif
    mov     edi, ebx
    mov     rsi, r14
    call    expert_dma_bundle
%ifdef MOE_ACCOUNT
    mov     rdi, r15
    call    moe_gpu_end
%endif
    lea     eax, [r13d + 1]
.leave:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Not used by prefill. Copying a whole layer does reach ~19 GB/s when the
; source is already cached, but this host cannot keep the 63 GiB slab cached,
; the copy includes rare experts the GPU never runs, and reusing the pinned
; buffer on the next layer returned the wrong token. The wave loop below
; uploads one bundle at a time through the existing ring.
; ----------------------------------------------------------------------------
expert_alloc_pins:
    cmp     qword [rel g_exp_pin0], 0
    jne     .out
    mov     eax, [rel g_cfg_nexp]
    cmp     eax, 2
    jb      .out
    cmp     qword [rel g_local_slots], rax
    jb      .out
    sub     rsp, 8
    mov     ecx, eax
    shr     ecx, 1
    mov     [rel g_exp_half_count], ecx
    mov     edx, eax
    sub     edx, ecx
    mov     [rel g_exp_second_count], edx
    mov     rax, [rel g_exp_bundle_bytes]
    imul    rax, rdx
    mov     [rel g_exp_pin_bytes], rax
    mov     rax, [rel g_exp_bundle_bytes]
    mov     ecx, [rel g_exp_half_count]
    imul    rax, rcx
    mov     [rel g_exp_half_bytes], rax
    mov     rdi, [rel g_exp_pin_bytes]
    call    cuda_host_alloc
    test    rax, rax
    jz      .fail_first
    mov     [rel g_exp_pin0], rax
    mov     rdi, [rel g_exp_pin_bytes]
    call    cuda_host_alloc
    test    rax, rax
    jz      .fail
    mov     [rel g_exp_pin1], rax
    mov     dword [rel g_exp_loaded_layer], -1
    mov     edi, 2
    lea     rsi, [rel msg_layer_pin]
    call    write_cstr
    add     rsp, 8
.out:
    ret
.fail_first:
    add     rsp, 8
    ret
.fail:
    mov     qword [rel g_exp_pin0], 0
    add     rsp, 8
    ret

; void expert_prefetch_first_half(const LayerDesc *ld, uint32 layer_idx)
global expert_prefetch_first_half
expert_prefetch_first_half:
    cmp     qword [rel g_exp_pin0], 0
    jz      .ret
    mov     eax, [rel g_cfg_nexp]
    cmp     qword [rel g_local_slots], rax
    jb      .ret
    cmp     esi, [rel g_exp_loaded_layer]
    je      .ret
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12d, esi
    ; The previous layer's DMA still reads these pinned pages until its kernel
    ; has retired. Waiting here keeps the next fill from racing that DMA.
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync
    mov     rdi, [rel g_exp_key_to_slot]
    mov     rcx, [rel g_expert_cache_total]
    mov     eax, -1
    cld
    rep     stosd
    mov     rax, [rel g_exp_host_base]
    add     rax, [rbx + LD_MOE_GATE_UP_WQ]
    mov     [rel g_exp_layer_src], rax
    mov     rdi, [rel g_exp_pin0]
    mov     rsi, rax
    mov     rdx, [rel g_exp_half_bytes]
    call    memcpy
    mov     byte [rel g_exp_primed], 1
    add     rsp, 8
    pop     r12
    pop     rbx
.ret:
    ret

; DMA count experts starting at eid_base from a contiguous pinned bundle array.
; rdi = pin, esi = eid_base, edx = count
expert_dma_range:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13d, esi
    mov     r14d, edx
    xor     r15d, r15d
.lp:
    cmp     r15d, r14d
    jge     .done
    mov     rax, [rel g_exp_bundle_bytes]
    imul    rax, r15
    add     rax, r12
    mov     rbx, rax
    mov     eax, r13d
    add     eax, r15d

    mov     edi, eax
    imul    rdi, qword [rel g_exp_gu_wq_b]
    add     rdi, [rel g_d_cache_gu_wq]
    mov     rsi, rbx
    mov     rdx, qword [rel g_exp_gu_wq_b]
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

    mov     edi, r13d
    add     edi, r15d
    imul    rdi, qword [rel g_exp_gu_ws_b]
    add     rdi, [rel g_d_cache_gu_ws]
    mov     rsi, rbx
    add     rsi, [rel g_exp_off_gu_ws]
    mov     rdx, qword [rel g_exp_gu_ws_b]
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

    mov     edi, r13d
    add     edi, r15d
    imul    rdi, qword [rel g_exp_dn_wq_b]
    add     rdi, [rel g_d_cache_dn_wq]
    mov     rsi, rbx
    add     rsi, [rel g_exp_off_dn_wq]
    mov     rdx, qword [rel g_exp_dn_wq_b]
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

    mov     edi, r13d
    add     edi, r15d
    imul    rdi, qword [rel g_exp_dn_ws_b]
    add     rdi, [rel g_d_cache_dn_ws]
    mov     rsi, rbx
    add     rsi, [rel g_exp_off_dn_ws]
    mov     rdx, qword [rel g_exp_dn_ws_b]
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

    inc     r15d
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

expert_mark_gpu_eids:
    push    rbx
    push    r12
    push    r13
    mov     r12, [rel g_exp_dma_base]
    add     r12, DMA_OFF_PF_IN
    mov     r13d, [rel g_pf_wave_total]
    xor     ebx, ebx
.lp:
    cmp     ebx, r13d
    jge     .done
    mov     eax, ebx
    shl     eax, 4
    mov     ecx, [r12 + rax + 16]
    mov     eax, [rel g_pf_cur_layer]
    imul    eax, [rel g_cfg_nexp]
    add     eax, ecx
    mov     rdx, [rel g_exp_key_to_slot]
    mov     [rdx + rax * 4], ecx
    inc     ebx
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Copy and DMA the layer that expert_prefetch_first_half started.
; Preserves every callee-saved register. Returns nothing.
expert_finish_bulk:
    cmp     byte [rel g_exp_primed], 0
    jz      .ret
    push    rbx
    mov     rdi, [rel g_exp_pin0]
    xor     esi, esi
    mov     edx, [rel g_exp_half_count]
    call    expert_dma_range
    mov     rdi, [rel g_exp_pin1]
    mov     rsi, [rel g_exp_layer_src]
    add     rsi, [rel g_exp_half_bytes]
    mov     ecx, [rel g_exp_second_count]
    mov     rax, [rel g_exp_bundle_bytes]
    imul    rax, rcx
    mov     rdx, rax
    call    memcpy
    mov     rdi, [rel g_exp_pin1]
    mov     esi, [rel g_exp_half_count]
    mov     edx, [rel g_exp_second_count]
    call    expert_dma_range
    call    expert_mark_gpu_eids
    mov     eax, [rel g_pf_cur_layer]
    mov     [rel g_exp_loaded_layer], eax
    mov     byte [rel g_exp_primed], 0
    pop     rbx
.ret:
    ret

; A calibrated CPU pool can take misses outside a half-layer quota.
; Without it, keep the GPU cache useful independently of CPU throughput.
expert_cache_arm_layers:
    mov     byte [rel g_exp_per_layer], 0
    mov     byte [rel g_exp_quota_armed], 0
    mov     dword [rel g_exp_gpu_keep], 0
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .out
    mov     eax, [rel g_cfg_nlayers]
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_dual_gpu], 0
    je      .layers
    shr     eax, 1
.layers:
%endif
    test    eax, eax
    jz      .out
    cmp     eax, 64
    ja      .out
    mov     [rel g_exp_local_layers], eax
    mov     dword [rel g_exp_swap_base], 0
    mov     dword [rel g_exp_swap_n], 0
%ifdef MODEL_DUAL_GPU
    cmp     byte [rel g_dual_gpu], 0
    je      .cpu_policy
    cmp     qword [rel g_expert_cache_budget_mb], 0
    jne     .cpu_policy
    sub     rsp, 8
    call    expert_cpu_enabled
    add     rsp, 8
    test    eax, eax
    jz      expert_cache_arm_gpu
.cpu_policy:
%endif
    mov     ecx, [rel g_exp_local_layers]
    mov     rax, [rel g_local_slots]
    cmp     rax, EXP_SWAP_SLOTS + EXP_MIN_SLOTS
    jb      .divide_slots
    sub     rax, EXP_SWAP_SLOTS
    mov     [rel g_exp_swap_base], eax
    mov     dword [rel g_exp_swap_n], EXP_SWAP_SLOTS
.divide_slots:
    xor     edx, edx
    div     rcx
    test    eax, eax
    jz      .out
    mov     [rel g_exp_layer_q], eax
    mov     ecx, [rel g_cfg_nexp]
    shr     ecx, 1
    cmp     eax, ecx
    jb      .out
    xor     ecx, ecx
.cursors:
    cmp     ecx, [rel g_exp_local_layers]
    jae     .on
    mov     eax, ecx
    imul    eax, [rel g_exp_layer_q]
    mov     r8, rcx
    lea     r9, [rel g_layer_cursor]
    mov     [r9 + r8 * 4], eax
    inc     ecx
    jmp     .cursors
.on:
    mov     byte [rel g_exp_per_layer], 1
    cmp     dword [rel g_exp_swap_n], 0
    je      .out
    mov     eax, [rel g_exp_swap_base]
    dec     eax
    mov     [rel g_lru_tail], eax
    mov     rcx, [rel g_slot_nodes]
    shl     rax, 4
    mov     dword [rcx + rax + 8], -1
.out:
    ret

; Allow enough space for one dense layer. With L layers, E experts and S
; slots, (L-1)*K hot entries + E current entries must fit. No hard reservation:
; sparse prompts and decode can still use every slot on the card.
; A single-layer cache or a fully resident model needs no partition.
expert_cache_arm_gpu:
    mov     ecx, [rel g_exp_local_layers]
    dec     ecx
    jz      .out
    mov     esi, [rel g_cfg_nexp]
    cmp     esi, MODEL_MAX_EXPERTS
    ja      .out
    mov     eax, [rel g_local_slots]
    sub     eax, esi
    jbe     .out
    xor     edx, edx
    div     ecx
    test    eax, eax
    jz      .out
    cmp     eax, esi
    jae     .out
    mov     [rel g_exp_gpu_keep], eax
.out:
    ret

; ebx = layer * nexp + eid, r13d = eid. eax = slot, or -1 when the layer is full.
; Does not evict. The last layer owns the slots left over from the division.
layer_take_slot:
    mov     eax, ebx
    sub     eax, r13d
    xor     edx, edx
    mov     ecx, [rel g_cfg_nexp]
    test    ecx, ecx
    jz      .none
    div     ecx
    mov     ecx, [rel g_exp_local_layers]
    cmp     eax, ecx
    jb      .local
    sub     eax, ecx
.local:
    cmp     eax, ecx
    jae     .none
    mov     esi, eax
    lea     edx, [esi + 1]
    mov     eax, [rel g_exp_layer_q]
    imul    eax, edx
    cmp     edx, ecx
    jne     .hi
    mov     eax, [rel g_exp_swap_base]
    test    eax, eax
    jnz     .hi
    mov     eax, dword [rel g_local_slots]
.hi:
    lea     r8, [rel g_layer_cursor]
    mov     edx, [r8 + rsi * 4]
    cmp     edx, eax
    jae     .none
    inc     dword [r8 + rsi * 4]
    mov     eax, edx
    ret
.none:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; Helper: expert_resolve_slot(rdi = ld, esi = layer_idx, edx = eid, ecx = stage_idx)
; Returns: eax = slot, edx = next_stage_idx
; ----------------------------------------------------------------------------
expert_resolve_slot:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                 ; 5*8 + 8 = 48 (16B aligned)

    mov     r12, rdi            ; ld
    mov     r13d, edx           ; eid
    mov     r14d, ecx           ; stage_idx

    mov     ebx, esi
    imul    ebx, [rel g_cfg_nexp]
    add     ebx, r13d           ; ebx = key

    mov     r15, [rel g_exp_key_to_slot]
    mov     eax, [r15 + rbx * 4]
    test    eax, eax
    js      .miss

    ; Hit
    mov     r12d, eax           ; slot
    inc     qword [rel g_expert_cache_hits]
    mov     rax, [rel g_slot_nodes]
    mov     rcx, r12
    shl     rcx, 4
    mov     edx, [rel g_cache_stamp]
    mov     [rax + rcx + 12], edx
    mov     edi, r12d
    call    lru_move_to_head
    mov     eax, r12d
    mov     edx, r14d
    jmp     .ret

.miss:
    inc     qword [rel g_expert_cache_misses]
    cmp     byte [rel g_exp_quota_armed], 0
    je      .lru_miss
    call    layer_take_slot
    test    eax, eax
    jns     .have_slot
.lru_miss:
    call    lru_acquire_victim
.have_slot:
    mov     [r15 + rbx * 4], eax
    mov     r15d, eax           ; slot

    mov     rcx, [rel g_slot_nodes]
    mov     rax, r15
    shl     rax, 4
    mov     [rcx + rax + 0], ebx
    mov     edx, [rel g_cache_stamp]
    mov     [rcx + rax + 12], edx

    mov     edi, r15d
    call    lru_move_to_head

    ; host_bundle = g_exp_host_base + ld->gu_wq + eid * g_exp_bundle_bytes
    mov     rsi, [rel g_exp_bundle_bytes]
    imul    rsi, r13
    add     rsi, [r12 + LD_MOE_GATE_UP_WQ]
    add     rsi, [rel g_exp_host_base]
    mov     edi, r15d
    mov     edx, r14d
    call    expert_stage_and_upload
    mov     edx, eax
    mov     eax, r15d

.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; CUdeviceptr expert_cache_prepare_decode(const LayerDesc *ld, uint32 layer_idx)
; Resolves & uploads top_k routed experts for one decode token, returning
; the CUdeviceptr of slot IDs for moe_gate_up_dp4a / moe_down_dp4a.
; ----------------------------------------------------------------------------
expert_cache_prepare_decode:
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    je      .host_decode
    mov     rax, [rel g_d_exp_ids]
    ret

.host_decode:
    mov     qword [rel g_pf_cur_ld], 0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8              ; 6*8 + 8 + 8 = 64 (16B aligned)

    mov     r12, rdi            ; ld
    mov     r13d, esi           ; layer_idx
    mov     rbx, [rel g_exp_dma_base]
    mov     r14d, [rel g_cfg_topk]
%ifdef STREAM_OVERLAP
    mov     rdi, [rel g_exp_copy_stream]
    test    rdi, rdi
    jz      .copy_idle
    call    prefill_yield_sync
.copy_idle:
%endif

    ; Download active expert IDs for this layer
    mov     rdi, rbx
    mov     rsi, [rel g_d_exp_ids]
    mov     edx, r14d
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async

    mov     rdi, [rel g_stream]
    call    prefill_yield_sync

%ifdef MOE_ACCOUNT
    call    moe_collect
    mov     edi, r13d
    lea     rsi, [rbx + DMA_OFF_EXP_IDS]
    mov     edx, r14d
    call    moe_decode_routes
%endif
    call    advance_cache_stamp
    xor     ebp, ebp            ; k = 0
    xor     r15d, r15d          ; stage_idx = 0
.lp:
    cmp     ebp, r14d
    jge     .upload_slots
    mov     rdi, r12
    mov     esi, r13d
    mov     edx, [rbx + DMA_OFF_EXP_IDS + rbp * 4]
    mov     ecx, r15d
    call    expert_resolve_slot
    mov     [rbx + DMA_OFF_SLOT_IDS + rbp * 4], eax
    mov     r15d, edx
    inc     ebp
    jmp     .lp

.upload_slots:
    mov     rdi, [rel g_d_exp_slot_ids]
    lea     rsi, [rbx + DMA_OFF_SLOT_IDS]
    mov     edx, r14d
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

    mov     rax, [rel g_d_exp_slot_ids]
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; CUdeviceptr expert_cache_prepare_host_ids(ld, layer, host_ids, count)
; Resolves a host list of expert IDs for the current GPU and uploads slots.
; ----------------------------------------------------------------------------
expert_cache_prepare_host_ids:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8              ; 6*8 + 8 + 8 = 64 (16B aligned)

    mov     r12, rdi
    mov     r13d, esi
    mov     r14d, ecx
    mov     r15, rdx
    mov     qword [rel g_pf_cur_ld], 0
%ifdef STREAM_OVERLAP
    mov     rdi, [rel g_exp_copy_stream]
    test    rdi, rdi
    jz      .copy_idle
    call    prefill_yield_sync
.copy_idle:
%endif
    mov     rdi, [rel g_stream]
    call    prefill_yield_sync
    mov     rdi, [rel g_exp_dma_base]
    mov     rsi, r15
    mov     edx, r14d
    shl     rdx, 2
    call    memcpy
    mov     rbx, [rel g_exp_dma_base]
    call    advance_cache_stamp
    xor     ebp, ebp
    xor     r15d, r15d
.lp:
    cmp     ebp, r14d
    jge     .upload_slots
    mov     rdi, r12
    mov     esi, r13d
    mov     edx, [rbx + DMA_OFF_EXP_IDS + rbp * 4]
    mov     ecx, r15d
    call    expert_resolve_slot
    mov     [rbx + DMA_OFF_SLOT_IDS + rbp * 4], eax
    mov     r15d, edx
    inc     ebp
    jmp     .lp

.upload_slots:
    mov     rdi, [rel g_d_exp_slot_ids]
    lea     rsi, [rbx + DMA_OFF_SLOT_IDS]
    mov     edx, r14d
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
    mov     rax, [rel g_d_exp_slot_ids]

    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void expert_cache_prefer_resident(void)
; Puts tasks whose expert is already cached for this layer ahead of the rest.
; The following wave can hit those slots before a miss evicts them.
; ----------------------------------------------------------------------------
global expert_cache_prefer_resident
expert_cache_prefer_resident:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, [rel g_pf_wave_total]
    test    ebx, ebx
    jz      .out
    mov     r12, [rel g_exp_dma_base]
    lea     r13, [r12 + DMA_OFF_PF_IN]
    lea     r14, [r12 + DMA_OFF_PF_WAVE + 16]
    xor     r15d, r15d
    xor     ecx, ecx
.hits:
    cmp     ecx, ebx
    jge     .misses
    call    .is_resident
    test    eax, eax
    jz      .next_hit
    call    .take
.next_hit:
    inc     ecx
    jmp     .hits
.misses:
%ifdef STREAM_OVERLAP
    cmp     dword [rel g_exp_gpu_keep], 0
    je      .unsplit
    cmp     dword [rel g_pf_B], EXP_LONG_PROMPT
    jb      .unsplit
    cmp     r15d, ebx
    je      .unsplit
    mov     [rel stream_resident_tiles], r15d
.unsplit:
%endif
    xor     ecx, ecx
.miss_lp:
    cmp     ecx, ebx
    jge     .write_back
    call    .is_resident
    test    eax, eax
    jnz     .next_miss
    call    .take
.next_miss:
    inc     ecx
    jmp     .miss_lp
.write_back:
    xor     ecx, ecx
.back:
    cmp     ecx, r15d
    jge     .out
    mov     rax, rcx
    shl     rax, 4
    mov     r8, [r14 + rax]
    mov     r9, [r14 + rax + 8]
    mov     [r13 + rax + 16], r8
    mov     [r13 + rax + 24], r9
    inc     ecx
    jmp     .back
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ecx = task index. eax = 1 when that expert is already cached for this layer.
.is_resident:
    lea     rax, [rcx + 1]
    shl     rax, 4
    mov     edx, [r13 + rax]
    mov     eax, [rel g_pf_cur_layer]
    imul    eax, [rel g_cfg_nexp]
    add     eax, edx
    mov     r10, [rel g_exp_key_to_slot]
    cmp     dword [r10 + rax * 4], 0
    setge   al
    movzx   eax, al
    ret

; Copy task ecx onto the wave scratch at r15, then advance r15.
.take:
    lea     rax, [rcx + 1]
    shl     rax, 4
    mov     r8, [r13 + rax]
    mov     r9, [r13 + rax + 8]
    mov     rax, r15
    shl     rax, 4
    mov     [r14 + rax], r8
    mov     [r14 + rax + 8], r9
    inc     r15d
    ret

; edi = device. Only the GPU-only policy reserves room for a whole layer.
; The other policies keep their own admission and eviction rules.
global expert_cache_begin_layer_pair
expert_cache_begin_layer_pair:
    cmp     dword [rel g_exp_gpu_keep], 0
    je      .done
    imul    eax, edi, MODEL_MAX_EXPERTS * 4
    lea     rdi, [rel pair_routes]
    add     rdi, rax
    mov     [rel g_exp_pair_routes], rdi
    mov     ecx, [rel g_cfg_nexp]
    xor     eax, eax
    rep     stosd
.done:
    ret

global expert_cache_end_layer_pair
expert_cache_end_layer_pair:
    mov     rdi, [rel g_exp_pair_routes]
    test    rdi, rdi
    jz      .done
    mov     qword [rel g_exp_pair_routes], 0
    jmp     expert_protect_counts
.done:
    ret

; Never demote the first half's slots before the second half has used them.
expert_protect_hot:
    cmp     qword [rel g_exp_pair_routes], 0
    jne     .done
    sub     rsp, MODEL_MAX_EXPERTS * 4 + 8
    mov     rdi, rsp
    mov     esi, [rel g_cfg_nexp]
    mov     rdx, [rel g_exp_dma_base]
    add     rdx, DMA_OFF_PF_IN
    mov     ecx, [rel g_pf_wave_total]
    call    expert_count_routes
    mov     rdi, rsp
    call    expert_protect_counts
    add     rsp, MODEL_MAX_EXPERTS * 4 + 8
.done:
    ret

; rdi = complete layer counts, independent of window and upload order.
expert_protect_counts:
    push    rbx
    push    r12
    sub     rsp, MODEL_MAX_EXPERTS + 24
    mov     r12, rdi
    mov     [rsp], r12
    lea     rdi, [rsp + 24]
    mov     [rsp + 8], rdi
    mov     ecx, [rel g_cfg_nexp]
    xor     eax, eax
    rep     stosb
    mov     eax, [rel g_cfg_nexp]
    mov     [rsp + 16], eax
    mov     eax, [rel g_exp_gpu_keep]
    mov     [rsp + 20], eax
    mov     rdi, rsp
    call    expert_rank_admit
    xor     ebx, ebx
.expert:
    cmp     dword [r12 + rbx * 4], 0
    je      .next
    cmp     byte [rsp + 24 + rbx], 0
    jne     .next
    mov     eax, [rel g_pf_cur_layer]
    imul    eax, [rel g_cfg_nexp]
    add     eax, ebx
    mov     rdx, [rel g_exp_key_to_slot]
    mov     edi, [rdx + rax * 4]
    test    edi, edi
    js      .next
    call    lru_demote
.next:
    inc     ebx
    cmp     ebx, [rel g_cfg_nexp]
    jb      .expert
    add     rsp, MODEL_MAX_EXPERTS + 24
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint32 expert_cache_begin_prefill(const LayerDesc *ld, uint32 layer_idx)
; Downloads moe_bucket_tokens output task table and initializes wave cursor.
; ----------------------------------------------------------------------------
expert_cache_begin_prefill:
    push    rbx
    push    r12
    sub     rsp, 8              ; 2*8 + 8 + 8 = 32 (16B aligned)

    mov     byte [rel g_exp_overlap], 0
    mov     byte [rel g_exp_quota_armed], 0
    mov     qword [rel g_exp_upload_stream], 0
    mov     [rel g_pf_cur_ld], rdi
    mov     [rel g_pf_cur_layer], esi
    mov     dword [rel g_pf_wave_cursor], 0
%ifdef STREAM_OVERLAP
    call    stream_reset_layer
%endif

    mov     eax, [rel g_pf_B]
    imul    eax, [rel g_cfg_topk]
    shr     eax, 5
    add     eax, [rel g_cfg_nexp]
    inc     eax
    shl     rax, 4
    mov     rdx, PF_TASKS_MAX_BYTES
    cmp     rax, rdx
    cmova   rax, rdx
    mov     rdx, rax

    mov     rbx, [rel g_exp_dma_base]
    lea     rdi, [rbx + DMA_OFF_PF_IN]
    mov     rsi, [rel g_d_pf_moe_tasks]
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async

    mov     rdi, [rel g_stream]
    call    prefill_yield_sync

%ifdef MOE_ACCOUNT
    call    moe_collect
    mov     edi, [rel g_pf_cur_layer]
    lea     rsi, [rbx + DMA_OFF_PF_IN]
    call    moe_prefill_routes
%endif
    mov     eax, [rbx + DMA_OFF_PF_IN]
    mov     [rel g_pf_wave_total], eax
    mov     rdi, [rel g_exp_pair_routes]
    test    rdi, rdi
    jz      .ready
    mov     esi, [rel g_cfg_nexp]
    lea     rdx, [rbx + DMA_OFF_PF_IN]
    mov     ecx, eax
    call    expert_accumulate_routes
    mov     eax, [rel g_pf_wave_total]
.ready:

    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void expert_cache_rewind_prefill(void)
; Syncs g_stream so Phase 1 moe_gu_tc + quantize_q8_0_blockmajor finish before
; Phase 2 Wave 0 evicts any slots or overwrites g_d_pf_moe_tasks, then rewinds
; g_pf_wave_cursor = 0.
; ----------------------------------------------------------------------------
expert_cache_rewind_prefill:
    sub     rsp, 8              ; 16B aligned
    mov     rdi, [rel g_stream]
    call    prefill_yield_sync
    mov     dword [rel g_pf_wave_cursor], 0
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; uint32 expert_cache_next_prefill_wave(void)
; Partitions remaining tasks into one wave fitting within cache slots, stages
; misses via async HtoD, rewrites task expert IDs -> cache slots, and uploads
; the wave task table to g_d_pf_moe_tasks. Returns 0 when all tiles complete.
; ----------------------------------------------------------------------------
expert_cache_next_prefill_wave:
    ; The batches below reuse a bank after the copy finishes, while the
    ; kernel that still reads those weights is running. A 4,096-token
    ; read on that path returned token 196. The overlap scheduler records
    ; the compute stream before it fills a bank again.
    cmp     byte [rel g_exp_overlap], 0
    jne     expert_overlap_wave
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40             ; 6*8 + 8 + 40 = 96 (16B aligned)

    mov     ebx, [rel g_pf_wave_cursor]
    cmp     ebx, [rel g_pf_wave_total]
    jae     .empty

    mov     byte [rsp + 36], 0  ; bit 0 = miss_batch, bit 1 = resident_wave
    mov     byte [rsp + 37], 0  ; bank (0 or 1)
    mov     r12, [rel g_exp_dma_base]
    lea     rax, [r12 + DMA_OFF_PF_IN]
    mov     [rsp + 0], rax      ; tasks_in
    lea     rax, [r12 + DMA_OFF_PF_WAVE]
    mov     [rsp + 8], rax      ; tasks_wave

%ifdef STREAM_OVERLAP
    mov     eax, [rel stream_resident_tiles]
    test    eax, eax
    js      .normal
    cmp     ebx, eax
    jae     .miss_batch
    ; Resident wave: runs on g_stream using bank 0 table with zero copy waits.
    mov     byte [rsp + 36], 2
    call    advance_cache_stamp
    jmp     .tile_init
.miss_batch:
    ; Miss batch: alternates banks 1 <-> 0 so batch k+1 uploads on
    ; g_exp_copy_stream while g_stream executes batch k (or resident wave).
    test    ebx, ebx
    jnz     .miss_bank
    call    advance_cache_stamp
.miss_bank:
    mov     eax, [rel stream_miss_seq]
    inc     eax
    mov     [rel stream_miss_seq], eax
    and     eax, STREAM_BANKS - 1
    mov     [rsp + 37], al
    mov     byte [rsp + 36], 1
    mov     edi, eax
    call    stream_begin_batch
    cmp     byte [rsp + 37], 0
    je      .tile_init
    lea     rax, [r12 + DMA_OFF_PF_MISSES]
    mov     [rsp + 8], rax
    jmp     .tile_init
.normal:
%endif
    ; Wait for previous wave kernels before evicting cache slots or reusing host_pf_tasks_wave
    test    ebx, ebx
    jz      .start_wave
    mov     rdi, [rel g_stream]
    call    prefill_yield_sync

.start_wave:
    call    advance_cache_stamp
.tile_init:

    xor     ebp, ebp            ; wave_tiles = 0
    xor     r13d, r13d          ; distinct_eids = 0
    xor     r14d, r14d          ; stage_idx = 0
    mov     dword [rsp + 16], 0xFFFFFFFF ; prev_eid
    mov     dword [rsp + 20], 0          ; prev_slot

.tile_lp:
    cmp     ebx, [rel g_pf_wave_total]
    jae     .wave_ready

    mov     rax, [rsp + 0]
    mov     rcx, rbx
    shl     rcx, 4
    add     rax, rcx
    mov     edx, [rax + 16 + 0] ; eid
    mov     r8d, [rax + 16 + 4] ; pos
    mov     r9d, [rax + 16 + 8] ; limit
    mov     r10d, [rax + 16 + 12] ; rsv

    cmp     edx, [rsp + 16]
    je      .emit_tile

%ifdef STREAM_OVERLAP
    test    byte [rsp + 36], 1
    jz      .check_local_cap
    cmp     r13d, STREAM_BANK_SLOTS
    jae     .wave_ready
    jmp     .cap_ok
.check_local_cap:
%endif
    cmp     r13d, [rel g_local_slots]
    jae     .wave_ready
.cap_ok:

    mov     [rsp + 16], edx
    mov     [rsp + 24], r8d
    mov     [rsp + 28], r9d
    mov     [rsp + 32], r10d

    mov     rdi, [rel g_pf_cur_ld]
    mov     esi, [rel g_pf_cur_layer]
    mov     ecx, r14d
    call    expert_resolve_slot
    mov     [rsp + 20], eax     ; prev_slot
    mov     r14d, edx           ; stage_idx
    inc     r13d

    mov     r8d, [rsp + 24]
    mov     r9d, [rsp + 28]
    mov     r10d, [rsp + 32]

.emit_tile:
    mov     rax, [rsp + 8]
    mov     rcx, rbp
    shl     rcx, 4
    add     rax, rcx
    mov     r11d, [rsp + 20]
    mov     [rax + 16 + 0], r11d
    mov     [rax + 16 + 4], r8d
    mov     [rax + 16 + 8], r9d
    mov     [rax + 16 + 12], r10d

    inc     ebp
    inc     ebx
%ifdef STREAM_OVERLAP
    test    byte [rsp + 36], 2
    jz      .tile_lp
    cmp     ebx, [rel stream_resident_tiles]
    je      .resident_ready
%endif
    jmp     .tile_lp

%ifdef STREAM_OVERLAP
.resident_ready:
    mov     [rel stream_resident_count], r13d
    mov     [rel stream_layer_distinct], r13d
    mov     [rel g_pf_wave_cursor], ebx
    jmp     .send_wave
%endif
.wave_ready:
    mov     [rel g_pf_wave_cursor], ebx
%ifdef STREAM_OVERLAP
    test    byte [rsp + 36], 1
    jz      .rank
    movzx   edi, byte [rsp + 37]
    mov     esi, r14d
    call    stream_finish_batch
    add     [rel stream_layer_distinct], r13d
    cmp     ebx, [rel g_pf_wave_total]
    jb      .send_wave
    mov     eax, [rel g_exp_gpu_keep]
    test    eax, eax
    jz      .send_wave
    cmp     [rel stream_layer_distinct], eax
    jbe     .send_wave
    call    expert_protect_hot
    jmp     .send_wave
.rank:
%endif
    mov     eax, [rel g_exp_gpu_keep]
    test    eax, eax
    jz      .send_wave
    cmp     r13d, eax
    jbe     .send_wave
    call    expert_protect_hot
.send_wave:
    mov     rsi, [rsp + 8]
    mov     [rsi], ebp          ; wave task header count

    mov     rdi, [rel g_d_pf_moe_tasks]
    lea     edx, [ebp + 1]
    shl     rdx, 4
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
%ifdef STREAM_OVERLAP
    cmp     byte [rsp + 36], 0
    je      .no_tbl_ev
    movzx   edi, byte [rsp + 37]
    call    stream_record_table
.no_tbl_ev:
%endif

    mov     eax, ebp
    jmp     .ret

.empty:
    xor     eax, eax
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; eax = 1 when this prompt copies misses while seated experts run.
; A short prompt keeps the one-word path: rare misses stay on the CPU.
; ----------------------------------------------------------------------------
expert_cache_arm_overlap:
    xor     eax, eax
    cmp     dword [rel g_pf_B], EXP_LONG_PROMPT
    jb      .no
    cmp     byte [rel g_exp_per_layer], 0
    je      .no
    cmp     dword [rel g_exp_swap_n], EXP_SWAP_SLOTS
    jne     .no
    push    rbx
    cmp     byte [rel g_exp_quota_armed], 0
    je      .no_pop
    mov     byte [rel g_exp_overlap], 1
    mov     byte [rel g_exp_overlap_phase], 0
    mov     byte [rel g_exp_prev_bank], 0xFF
    mov     byte [rel g_exp_bank_mask], 0
    mov     byte [rel g_exp_miss_waves], 0
    call    expert_ensure_copy_stream
    pop     rbx
    mov     eax, 1
    ret
.no_pop:
    pop     rbx
.no:
    ret

expert_ensure_copy_stream:
    cmp     qword [rel g_exp_copy_stream], 0
    jne     .have
    push    rbx
    call    cuda_stream_create
    mov     [rel g_exp_copy_stream], rax
    lea     rdi, [rel g_exp_copy_event]
    mov     esi, 2
    call    cuEventCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_event]
    call    cuda_check_or_die
    lea     rdi, [rel g_exp_copy_event + 8]
    mov     esi, 2
    call    cuEventCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_event]
    call    cuda_check_or_die
    lea     rdi, [rel g_exp_bank_event]
    mov     esi, 2
    call    cuEventCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_event]
    call    cuda_check_or_die
    lea     rdi, [rel g_exp_bank_event + 8]
    mov     esi, 2
    call    cuEventCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_event]
    call    cuda_check_or_die
    pop     rbx
.have:
    ret

; eax = bank whose temporary seats this wave may fill.
expert_overlap_open_bank:
    push    rbx
    sub     rsp, 16
    movzx   ebx, byte [rel g_exp_prev_bank]
    cmp     bl, 0xFF
    je      .pick
    lea     rdx, [rel g_exp_bank_event]
    mov     rdi, [rdx + rbx * 8]
    mov     rsi, [rel g_stream]
    call    cuEventRecord wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_record]
    call    cuda_check_or_die
    mov     cl, bl
    mov     al, 1
    shl     al, cl
    or      byte [rel g_exp_bank_mask], al
.pick:
    movzx   eax, byte [rel g_exp_miss_waves]
    and     eax, 1
    mov     ebx, eax
    inc     byte [rel g_exp_miss_waves]
    mov     cl, bl
    mov     al, 1
    shl     al, cl
    test    byte [rel g_exp_bank_mask], al
    jz      .have
    lea     rdx, [rel g_exp_bank_event]
    mov     rdi, [rdx + rbx * 8]
    call    cuEventSynchronize wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_sync_ev]
    call    cuda_check_or_die
.have:
    mov     [rel g_exp_prev_bank], bl
    mov     eax, ebx
    add     rsp, 16
    pop     rbx
    ret

; edx = eid, ecx = stage, r8d = bank, r9d = next temporary index.
; eax = slot, edx = next stage, r9d = updated temporary index.
; An empty layer slot becomes seated. A full layer borrows a temporary
; seat and does not remove anyone already seated.
expert_hold_miss:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     [rsp], r9d
    mov     r12d, edx
    mov     r14d, ecx
    mov     r15d, r8d
    mov     ebx, [rel g_pf_cur_layer]
    imul    ebx, [rel g_cfg_nexp]
    add     ebx, r12d
    mov     r13d, r12d
    call    layer_take_slot
    test    eax, eax
    jns     .publish
    mov     eax, [rel g_exp_swap_base]
    test    eax, eax
    jz      .none
    mov     ecx, r15d
    shl     ecx, 4
    add     eax, ecx
    add     eax, [rsp]
    mov     ecx, [rsp]
    inc     ecx
    cmp     ecx, EXP_STAGE_RING
    ja      .none
    mov     [rsp], ecx
    mov     r13d, eax
    mov     rcx, [rel g_slot_nodes]
    mov     rax, r13
    shl     rax, 4
    mov     edx, [rcx + rax]
    cmp     edx, -1
    je      .upload
    mov     r10, [rel g_exp_key_to_slot]
    mov     dword [r10 + rdx * 4], -1
    mov     dword [rcx + rax], -1
    jmp     .upload
.publish:
    mov     r13d, eax
    mov     r10, [rel g_exp_key_to_slot]
    mov     [r10 + rbx * 4], eax
    mov     rcx, [rel g_slot_nodes]
    mov     rax, r13
    shl     rax, 4
    mov     [rcx + rax], ebx
    mov     edx, [rel g_cache_stamp]
    mov     [rcx + rax + 12], edx
    mov     edi, r13d
    call    lru_move_to_head
.upload:
    mov     rsi, [rel g_exp_bundle_bytes]
    imul    rsi, r12
    mov     r10, [rel g_pf_cur_ld]
    add     rsi, [r10 + LD_MOE_GATE_UP_WQ]
    add     rsi, [rel g_exp_host_base]
    mov     edi, r13d
    mov     edx, r14d
    call    expert_stage_and_upload
    mov     edx, eax
    mov     eax, r13d
    mov     r9d, [rsp]
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.none:
    mov     edi, 2
    lea     rsi, [rel err_no_seat]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

; The host task table must stay unchanged until its HtoD finishes.
expert_ensure_table_event:
    cmp     qword [rel g_exp_tbl_event], 0
    jne     .have
    push    rbx
    lea     rdi, [rel g_exp_tbl_event]
    mov     esi, 2
    call    cuEventCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_event]
    call    cuda_check_or_die
    pop     rbx
.have:
    ret

expert_wait_table_copy:
    cmp     byte [rel g_exp_tbl_armed], 0
    je      .done
    call    expert_ensure_table_event
    mov     rdi, [rel g_exp_tbl_event]
    call    prefill_yield_event
    mov     edi, eax
    lea     rsi, [rel op_copy_sync_ev]
    call    cuda_check_or_die
    mov     byte [rel g_exp_tbl_armed], 0
.done:
    ret

expert_record_table_copy:
    call    expert_ensure_table_event
    mov     rdi, [rel g_exp_tbl_event]
    mov     rsi, [rel g_stream]
    call    cuEventRecord wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_record]
    call    cuda_check_or_die
    mov     byte [rel g_exp_tbl_armed], 1
    ret

; Seated experts return first. The caller runs their math, then the next
; call copies misses on the copy stream into seats that are empty or temporary.
expert_overlap_wave:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     rax, [rel g_exp_dma_base]
    add     rax, DMA_OFF_PF_IN
    mov     [rsp], rax
    add     rax, DMA_OFF_PF_WAVE - DMA_OFF_PF_IN
    mov     [rsp + 8], rax
    call    expert_wait_table_copy
    cmp     byte [rel g_exp_overlap_phase], 0
    jne     .misses
    xor     ebp, ebp
    xor     ebx, ebx
.res_tile:
    cmp     ebx, [rel g_pf_wave_total]
    jge     .res_done
    mov     rax, [rsp]
    mov     rcx, rbx
    shl     rcx, 4
    mov     edx, [rax + rcx + 16]
    mov     r8d, [rax + rcx + 20]
    mov     r9d, [rax + rcx + 24]
    mov     r10d, [rax + rcx + 28]
    mov     eax, [rel g_pf_cur_layer]
    imul    eax, [rel g_cfg_nexp]
    add     eax, edx
    mov     r11, [rel g_exp_key_to_slot]
    mov     ecx, [r11 + rax * 4]
    test    ecx, ecx
    js      .res_done
    mov     rax, [rsp + 8]
    mov     r11, rbp
    shl     r11, 4
    mov     [rax + r11 + 16], ecx
    mov     [rax + r11 + 20], r8d
    mov     [rax + r11 + 24], r9d
    mov     [rax + r11 + 28], r10d
    inc     ebp
    inc     ebx
    jmp     .res_tile
.res_done:
    mov     [rel g_pf_wave_cursor], ebx
    mov     byte [rel g_exp_overlap_phase], 1
    test    ebp, ebp
    jnz     .publish_compute
.misses:
    mov     ebx, [rel g_pf_wave_cursor]
    cmp     ebx, [rel g_pf_wave_total]
    jge     .done
    call    expert_overlap_open_bank
    mov     [rsp + 32], eax
    mov     rdi, [rel g_exp_copy_stream]
    call    prefill_yield_sync
    mov     rax, [rel g_exp_copy_stream]
    mov     [rel g_exp_upload_stream], rax
    mov     ebx, [rel g_pf_wave_cursor]
    xor     ebp, ebp
    mov     dword [rsp + 16], -1
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 36], 0
.miss_tile:
    cmp     ebx, [rel g_pf_wave_total]
    jge     .miss_ready
    mov     rax, [rsp]
    mov     rcx, rbx
    shl     rcx, 4
    mov     edx, [rax + rcx + 16]
    mov     r8d, [rax + rcx + 20]
    mov     r9d, [rax + rcx + 24]
    mov     r10d, [rax + rcx + 28]
    mov     [rsp + 52], edx
    mov     [rsp + 40], r8d
    mov     [rsp + 44], r9d
    mov     [rsp + 48], r10d
    cmp     edx, [rsp + 16]
    je      .miss_emit
    cmp     dword [rsp + 36], EXP_STAGE_RING
    jae     .miss_ready
    mov     ecx, [rsp + 24]
    mov     r8d, [rsp + 32]
    mov     r9d, [rsp + 28]
    mov     edx, [rsp + 52]
    call    expert_hold_miss
    mov     [rsp + 20], eax
    mov     [rsp + 24], edx
    mov     [rsp + 28], r9d
    mov     eax, [rsp + 52]
    mov     [rsp + 16], eax
    inc     dword [rsp + 36]
.miss_emit:
    mov     rax, [rsp + 8]
    mov     rcx, rbp
    shl     rcx, 4
    mov     edx, [rsp + 20]
    mov     [rax + rcx + 16], edx
    mov     edx, [rsp + 40]
    mov     [rax + rcx + 20], edx
    mov     edx, [rsp + 44]
    mov     [rax + rcx + 24], edx
    mov     edx, [rsp + 48]
    mov     [rax + rcx + 28], edx
    inc     ebp
    inc     ebx
    jmp     .miss_tile
.miss_ready:
    mov     [rel g_pf_wave_cursor], ebx
    mov     qword [rel g_exp_upload_stream], 0
    test    ebp, ebp
    jz      .done
    mov     eax, [rsp + 32]
    lea     rdi, [rel g_exp_copy_event]
    mov     rdi, [rdi + rax * 8]
    mov     rsi, [rel g_exp_copy_stream]
    call    cuEventRecord wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_record]
    call    cuda_check_or_die
    mov     eax, [rsp + 32]
    mov     rdi, [rel g_stream]
    lea     rsi, [rel g_exp_copy_event]
    mov     rsi, [rsi + rax * 8]
    xor     edx, edx
    call    cuStreamWaitEvent wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_wait]
    call    cuda_check_or_die
.publish_compute:
    mov     rax, [rsp + 8]
    mov     [rax], ebp
    mov     rdi, [rel g_d_pf_moe_tasks]
    mov     rsi, rax
    lea     edx, [ebp + 1]
    shl     rdx, 4
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
    call    expert_record_table_copy
    mov     eax, ebp
    jmp     .leave
.done:
    mov     byte [rel g_exp_overlap], 0
    xor     eax, eax
.leave:
    mov     qword [rel g_exp_upload_stream], 0
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
