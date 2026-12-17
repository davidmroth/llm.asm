; ============================================================================
; model.inc — Compile-Time Specialization Profile for Qwen4-35B-A3B (Qwen4MoE)
; Consumed by shared/cuda/engine_state.inc and 06-qwen4-cuda frontends.
; ============================================================================

%ifndef QWEN4_MODEL_PROFILE_INC
%define QWEN4_MODEL_PROFILE_INC

; --- Backbone & MoE Specialization Constants ---
%define MODEL_MAX_HIDDEN            2048
%define MODEL_MAX_HC_COUNT          4
%define MODEL_MAX_HC_D              8192
%define MODEL_MAX_EXPERTS           256
%define MODEL_ROUTER_BLOCK          256
%define MODEL_BUCKET_BLOCK          256
%define MODEL_VISION_HIDDEN         2048
%define MODEL_MAX_VISION_TOKENS     16384
%define MODEL_MAX_Q8_BYTES          16384
%define MODEL_MAX_Q8_META_BYTES     4096
%define MODEL_EXPERT_CACHE_MODE     0       ; EXPERT_RESIDENT_SLAB (full VRAM residency)
%define MODEL_BANNER_STR            "=== llm.asm Qwen4-35B-A3B Pure NASM + sm_86 PTX Engine ==="
%define MODEL_BIN_NAME              "qwen4-gpu"
%define MODEL_VISION_NAME           "qwen4-vision"

; --- Qwen4 ChatML & Multimodal Special Token IDs ---
%define Q4_TOK_ENDOFTEXT            248044
%define Q4_TOK_IM_START             248045
%define Q4_TOK_IM_END               248046
%define VISION_START                248053
%define VISION_END                  248054
%define IMAGE_PAD                   248056
%define Q4_TOK_THINK_S              248068
%define Q4_TOK_THINK_E              248069
%define Q4_TOK_USER                 846
%define Q4_TOK_ASSISTANT            74455
%define Q4_TOK_NL                   198
%define Q4_TOK_NL2                  271

%endif
