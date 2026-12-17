; ============================================================================
; model.inc — Compile-Time Specialization Profile for Qwen3.8-Flash-Next (Qwen4Exp)
; Consumed by shared/cuda/{engine_state.inc,cli_main.asm,worker_main.asm,vision.asm}.
; ============================================================================

%ifndef FLASH_NEXT_MODEL_PROFILE_INC
%define FLASH_NEXT_MODEL_PROFILE_INC

; --- Backbone & MoE Specialization Constants ---
%define MODEL_MAX_HIDDEN            2560
%define MODEL_MAX_HC_COUNT          4
%define MODEL_MAX_HC_D              10240
%define MODEL_MAX_EXPERTS           512
%define MODEL_ROUTER_BLOCK          256
%define MODEL_BUCKET_BLOCK          256
%define MODEL_VISION_HIDDEN         2560
%define MODEL_MAX_VISION_TOKENS     16384
%define MODEL_MAX_Q8_BYTES          16384
%define MODEL_MAX_Q8_META_BYTES     4096
%define MODEL_EXPERT_CACHE_MODE     0       ; overridden by Q4F_HOST_EXPERTS
%define MODEL_DUAL_GPU              1
%define MODEL_Q2_GGUF               1
%define Q2_NATIVE_CTX               262144
%define Q2_EXTENDED_CTX             524288
%define Q2_LAYERS                   48
%define Q2_EXPERTS                  512
%define Q2_BLOCKS                   (2560 * 640 / 64)
%define Q2_PLANE_BYTES              (Q2_EXPERTS * Q2_BLOCKS * 18)
%define Q2_LAYER_BYTES              (3 * Q2_PLANE_BYTES)
%define Q2_DEVICE_BYTES             (Q2_LAYER_BYTES * (Q2_LAYERS / 2))

%define MODEL_BANNER_STR            "=== llm.asm Qwen3.8-Flash-Next Pure NASM + sm_86 PTX Engine ==="
%define MODEL_BIN_NAME              "flash-next-gpu"
%define MODEL_VISION_NAME           "flash-next-vision"

; --- ChatML & Multimodal Special Token IDs (verified identical to Qwen4) ---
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
