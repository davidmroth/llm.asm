; ============================================================================
; expert_cache.asm — MoE Routed Expert Residency & Device Pointer Resolution
;
; Single responsibility:
;   Abstracts where routed MoE expert tensors (gate_up, down) live in memory.
;   - EXPERT_RESIDENT_SLAB (0): All experts permanently uploaded in g_d_slab
;     (zero extra allocations, zero synchronization, full CUDA Graph capture).
;   - Extensible seam for EXPERT_HOST_CACHED (1): host-backed dynamic LRU/LFU
;     expert cache for models exceeding VRAM capacity (e.g. Qwen3.8-Flash-Next).
; ============================================================================

bits 64
default rel

%define ENGINE_EXP_OWNER 1
%include "engine_state.inc"

section .bss
alignb 8
global g_expert_cache_mode
global g_expert_cache_hits
global g_expert_cache_misses
g_expert_cache_mode:    resd 1
g_expert_cache_pad:     resd 1
g_expert_cache_hits:    resq 1
g_expert_cache_misses:  resq 1

section .text
global expert_cache_init
global expert_cache_gate_up_ptrs
global expert_cache_down_ptrs

; ----------------------------------------------------------------------------
; void expert_cache_init(const void *model_hdr)
; Initializes MoE expert residency subsystem according to compile-time profile
; and binary header flags.
; ----------------------------------------------------------------------------
expert_cache_init:
    mov     dword [rel g_expert_cache_mode], MODEL_EXPERT_CACHE_MODE
    mov     qword [rel g_expert_cache_hits], 0
    mov     qword [rel g_expert_cache_misses], 0
    ret

; ----------------------------------------------------------------------------
; void expert_cache_gate_up_ptrs(const LayerDesc *ld)
; Input : rdi = host pointer to LayerDesc
; Output: rax = CUdeviceptr gate_up_wq, rcx = CUdeviceptr gate_up_ws
; Preserves all callee-saved registers and r8..r11, rdx, rsi.
; ----------------------------------------------------------------------------
expert_cache_gate_up_ptrs:
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [rdi + LD_MOE_GATE_UP_WQ]
    add     rcx, [rdi + LD_MOE_GATE_UP_WS]
    ret

; ----------------------------------------------------------------------------
; void expert_cache_down_ptrs(const LayerDesc *ld)
; Input : rdi = host pointer to LayerDesc
; Output: rax = CUdeviceptr down_wq, rcx = CUdeviceptr down_ws
; Preserves all callee-saved registers and r8..r11, rdx, rsi.
; ----------------------------------------------------------------------------
expert_cache_down_ptrs:
    mov     rax, [rel g_d_slab]
    mov     rcx, rax
    add     rax, [rdi + LD_MOE_DOWN_WQ]
    add     rcx, [rdi + LD_MOE_DOWN_WS]
    ret
