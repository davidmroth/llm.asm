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

extern sys_mmap_anon
extern sys_exit_group
extern write_cstr

extern cuda_alloc
extern cuda_free_bytes
extern cuda_host_register
extern cuda_htod_async
extern cuda_dtoh_async
extern cuda_stream_sync

%define EXP_STAGE_RING      16
%define EXP_MIN_SLOTS       16
%define EXP_HEADROOM_BYTES  (256 * 1024 * 1024)
%define SLOT_NODE_SIZE      16

; Pinned DMA layout:
;   +0      : host_exp_ids       (128 B, u32[32])
;   +128    : host_slot_ids      (128 B, u32[32])
;   +4096   : host_pf_tasks_in   (65536 B)
;   +69632  : host_pf_tasks_wave (65536 B)
;   +135168 : host_exp_stage     (EXP_STAGE_RING * exp_bundle_bytes)
%define DMA_OFF_EXP_IDS     0
%define DMA_OFF_SLOT_IDS    128
%define DMA_OFF_PF_IN       4096
%define DMA_OFF_PF_WAVE     69632
%define DMA_HDR_BYTES       135168
%define PF_TASKS_MAX_BYTES  65536

section .rodata
err_bad_exp_hdr:    db "[ERR] Invalid host expert bundle metadata", 10, 0
err_exp_mmap:       db "[ERR] Failed to mmap host expert cache metadata", 10, 0
err_exp_wave_cap:   db "[ERR] Expert cache wave exceeds slot capacity", 10, 0

section .bss
alignb 8
global g_expert_cache_mode
global g_expert_cache_budget_mb
global g_expert_cache_slots
global g_expert_cache_total
global g_expert_cache_bytes
global g_expert_cache_hits
global g_expert_cache_misses

g_expert_cache_mode:        resd 1
alignb 8
g_expert_cache_budget_mb:   resq 1
g_expert_cache_total:       resq 1
g_expert_cache_hits:        resq 1
g_expert_cache_misses:      resq 1
g_expert_cache_slots:       resq 1
g_expert_cache_bytes:       resq 1
g_cache_stamp:              resq 1
g_local_slots:              resq 1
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
cache_end:
%ifdef MODEL_DUAL_GPU
peer_cache: resb cache_end - g_cache_stamp
%endif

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
global expert_cache_gate_up_ptrs
global expert_cache_down_ptrs
global expert_cache_prepare_decode
global expert_cache_begin_prefill
global expert_cache_rewind_prefill
global expert_cache_next_prefill_wave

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
    mov     [rel g_local_slots], r14
    add     [rel g_expert_cache_slots], r14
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
; Helper: expert_stage_and_upload(edi = slot, rsi = host_bundle, edx = stage_idx)
; Returns: eax = next_stage_idx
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
    mov     r15, [rel g_stream]

    cmp     r13d, EXP_STAGE_RING
    jb      .copy_stage
    mov     rdi, r15
    call    cuda_stream_sync
    xor     r13d, r13d

.copy_stage:
    mov     rax, [rel g_exp_bundle_bytes]
    imul    rax, r13
    add     rax, DMA_HDR_BYTES
    add     rax, [rel g_exp_dma_base]
    mov     r14, rax            ; pinned stage buffer

    mov     rdi, r14
    mov     rsi, r12
    mov     rcx, [rel g_exp_bundle_bytes]
    shr     rcx, 3
    rep     movsq

    ; gu_wq
    mov     rdx, [rel g_exp_gu_wq_b]
    mov     rdi, rbx
    imul    rdi, rdx
    add     rdi, [rel g_d_cache_gu_wq]
    mov     rsi, r14
    mov     rcx, r15
    call    cuda_htod_async

    ; gu_ws
    mov     rdx, [rel g_exp_gu_ws_b]
    mov     rdi, rbx
    imul    rdi, rdx
    add     rdi, [rel g_d_cache_gu_ws]
    mov     rsi, r14
    add     rsi, [rel g_exp_off_gu_ws]
    mov     rcx, r15
    call    cuda_htod_async

    ; dn_wq
    mov     rdx, [rel g_exp_dn_wq_b]
    mov     rdi, rbx
    imul    rdi, rdx
    add     rdi, [rel g_d_cache_dn_wq]
    mov     rsi, r14
    add     rsi, [rel g_exp_off_dn_wq]
    mov     rcx, r15
    call    cuda_htod_async

    ; dn_ws
    mov     rdx, [rel g_exp_dn_ws_b]
    mov     rdi, rbx
    imul    rdi, rdx
    add     rdi, [rel g_d_cache_dn_ws]
    mov     rsi, r14
    add     rsi, [rel g_exp_off_dn_ws]
    mov     rcx, r15
    call    cuda_htod_async

    lea     eax, [r13d + 1]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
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
    call    lru_acquire_victim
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

    ; Download active expert IDs for this layer
    mov     rdi, rbx
    mov     rsi, [rel g_d_exp_ids]
    mov     edx, r14d
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_dtoh_async

    mov     rdi, [rel g_stream]
    call    cuda_stream_sync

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
; uint32 expert_cache_begin_prefill(const LayerDesc *ld, uint32 layer_idx)
; Downloads moe_bucket_tokens output task table and initializes wave cursor.
; ----------------------------------------------------------------------------
expert_cache_begin_prefill:
    push    rbx
    push    r12
    sub     rsp, 8              ; 2*8 + 8 + 8 = 32 (16B aligned)

    mov     [rel g_pf_cur_ld], rdi
    mov     [rel g_pf_cur_layer], esi
    mov     dword [rel g_pf_wave_cursor], 0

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
    call    cuda_stream_sync

    mov     eax, [rbx + DMA_OFF_PF_IN]
    mov     [rel g_pf_wave_total], eax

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
    call    cuda_stream_sync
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

    ; Wait for previous wave kernels before evicting cache slots or reusing host_pf_tasks_wave
    test    ebx, ebx
    jz      .start_wave
    mov     rdi, [rel g_stream]
    call    cuda_stream_sync

.start_wave:
    call    advance_cache_stamp
    mov     r12, [rel g_exp_dma_base]
    lea     rax, [r12 + DMA_OFF_PF_IN]
    mov     [rsp + 0], rax      ; tasks_in
    lea     rax, [r12 + DMA_OFF_PF_WAVE]
    mov     [rsp + 8], rax      ; tasks_wave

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

    cmp     r13d, [rel g_local_slots]
    jae     .wave_ready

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
    jmp     .tile_lp

.wave_ready:
    mov     [rel g_pf_wave_cursor], ebx
    mov     rsi, [rsp + 8]
    mov     [rsi], ebp          ; wave task header count

    mov     rdi, [rel g_d_pf_moe_tasks]
    lea     edx, [ebp + 1]
    shl     rdx, 4
    mov     rcx, [rel g_stream]
    call    cuda_htod_async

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
