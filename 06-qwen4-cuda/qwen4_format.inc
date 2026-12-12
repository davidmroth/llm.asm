; ============================================================================
; qwen4_format.inc — Binary format contract for Qwen4-35B-A3B (.asmbin v3 + PLE)
; Shared between export_qwen4.py and pure NASM CUDA host runtime.
; ============================================================================

%define Q4_MAGIC                0x344D5341  ; "ASM4"
%define Q4_VERSION              3
%define Q4_HDR_SIZE             256

%define PLE_MAGIC               0x34454C50  ; "PLE4"
%define PLE_VERSION             1
%define PLE_HDR_SIZE            512

; --- Layer types ---
%define LAYER_LINEAR_ATTN       0           ; Gated DeltaNet
%define LAYER_FULL_ATTN         1           ; Qwen Sparse / Full GQA Attention

; --- Qwen4 .asmbin v3 Header Offsets (256 bytes) ---
%define Q4H_MAGIC               0           ; u32 "ASM4"
%define Q4H_VERSION             4           ; u32 3
%define Q4H_HIDDEN_SIZE         8           ; u32 2048
%define Q4H_HC_COUNT            12          ; u32 4
%define Q4H_HC_LOWRANK          16          ; u32 256
%define Q4H_N_LAYERS            20          ; u32 40
%define Q4H_FULL_ATTN_INTERVAL  24          ; u32 4 (layer_idx % 4 == 3 -> full_attn)
%define Q4H_N_HEADS             28          ; u32 16
%define Q4H_N_KV_HEADS          32          ; u32 2
%define Q4H_HEAD_DIM            36          ; u32 256
%define Q4H_ROPE_DIM            40          ; u32 64  (partial_rotary_factor 0.25 * 256)
%define Q4H_LIN_K_HEADS         44          ; u32 16
%define Q4H_LIN_V_HEADS         48          ; u32 32
%define Q4H_LIN_HEAD_DIM        52          ; u32 128
%define Q4H_LIN_CONV_K          56          ; u32 4
%define Q4H_N_EXPERTS           60          ; u32 256
%define Q4H_TOP_K               64          ; u32 8
%define Q4H_MOE_INTER           68          ; u32 512
%define Q4H_SHARED_INTER        72          ; u32 512
%define Q4H_VOCAB_SIZE          76          ; u32 248320
%define Q4H_PLE_LAYER_IDX       80          ; u32 1   (ple_layer_ids=[2] -> 0-based idx 1; 0xFFFFFFFF if none)
%define Q4H_PLE_CONV_K          84          ; u32 4
%define Q4H_PLE_DILATION        88          ; u32 3   (ngram_size=3)
%define Q4H_EOS_TOKEN_ID        92          ; u32 248044
%define Q4H_HT_MASK             96          ; u32 tokenizer merge hash table mask
%define Q4H_RMS_EPS             100         ; f32 1e-6
%define Q4H_ROPE_THETA          104         ; f32 10000000.0
%define Q4H_FLAGS               108         ; u32 reserved

; Section byte offsets (all 64-byte aligned)
%define Q4H_OFF_TOKENIZER       112         ; u64 (host-only, same format as llm.asm)
%define Q4H_OFF_EMBED           120         ; u64 (host-only FP16 [vocab_size, hidden_size])
%define Q4H_OFF_GPU_SLAB        128         ; u64 (uploaded verbatim to RTX 3090 VRAM)
%define Q4H_GPU_SLAB_BYTES      136         ; u64 total bytes of GPU slab
%define Q4H_OFF_LAYER_DESC      144         ; u64 array of N_LAYERS LayerDesc structs (256B each)
%define Q4H_OFF_FINAL_HC        152         ; u64 relative to GPU_SLAB: final hyper_connection_mixer
%define Q4H_OFF_LM_HEAD_WQ      160         ; u64 relative to GPU_SLAB: lm_head Q4_0 nibbles
%define Q4H_OFF_LM_HEAD_WS      168         ; u64 relative to GPU_SLAB: lm_head FP16 scales
%define Q4H_OFF_PLE_GPU         176         ; u64 relative to GPU_SLAB: PLE GPU projection/conv/norm weights
%define Q4H_FILE_SIZE           184         ; u64 total .asmbin file size
%define Q4H_IDX_N_HEADS         192         ; u32 QSA indexer query heads (4)
%define Q4H_IDX_KV_HEADS        196         ; u32 QSA indexer KV heads (1)
%define Q4H_IDX_HEAD_DIM        200         ; u32 QSA indexer head_dim (128)
%define Q4H_IDX_BUDGET          204         ; u32 QSA token budget (2048)
%define Q4H_IDX_COMPRESS        208         ; u32 QSA compress ratio (4)

; --- Per-Layer Descriptor (256 bytes, all offsets relative to GPU_SLAB base) ---
; Every Q4_0 matrix stores (wq_off, ws_off) as a pair of u64 offsets.
%define LD_LAYER_TYPE           0           ; u32 (0=linear_attn, 1=full_attn)
%define LD_HAS_PLE              4           ; u32 (0 or 1)

; Attention Hyper-Connection (hc_norm[f32], down[q4], up[q4], inject[f32])
%define LD_AHC_NORM             8           ; u64 f32[8192]
%define LD_AHC_DOWN_WQ          16          ; u64 q4[256, 8192]
%define LD_AHC_DOWN_WS          24
%define LD_AHC_UP_WQ            32          ; u64 q4[8192, 256]
%define LD_AHC_UP_WS            40
%define LD_AHC_INJECT           48          ; u64 f32[4, 8192]

; Attention weights (union depending on LD_LAYER_TYPE):
;   Linear (Gated DeltaNet):
;     A0 = in_proj_qkv [8192, 2048] (q4)
;     A1 = in_proj_z   [4096, 2048] (q4)
;     A2 = out_proj    [2048, 4096] (q4)
;     A3 = in_proj_a   [32, 2048]   (f32)
;     A4 = in_proj_b   [32, 2048]   (f32)
;     A5 = conv1d      [8192, 4]    (f32)
;     A6 = A_log       [32]         (f32)
;     A7 = dt_bias     [32]         (f32)
;     A8 = norm        [128]        (f32, RMSNormGated)
;   Full (GQA + QK-Norm + output gate + QSA Indexer):
;     A0 = q_proj      [8192, 2048] (q4)
;     A1 = k_proj      [512, 2048]  (q4)
;     A2 = v_proj      [512, 2048]  (q4)
;     A3 = o_proj_wq   [2048, 4096] (q4)
;     A4 = o_proj_ws
;     A5 = q_norm      [256]        (f32)
;     A6 = k_norm      [256]        (f32)
;     A7 = QSA_IDX_DESC rel offset (or 0 if absent)
%define LD_ATTN_A0_WQ           56
%define LD_ATTN_A0_WS           64
%define LD_ATTN_A1_WQ           72
%define LD_ATTN_A1_WS           80
%define LD_ATTN_A2_WQ           88
%define LD_ATTN_A2_WS           96
%define LD_ATTN_A3              104
%define LD_ATTN_A4              112
%define LD_ATTN_A5              120
%define LD_ATTN_A6              128
%define LD_ATTN_A7              136
%define LD_ATTN_A8              144

; MLP Hyper-Connection
%define LD_MHC_NORM             152         ; u64 f32[8192]
%define LD_MHC_DOWN_WQ          160         ; u64 q4[256, 8192]
%define LD_MHC_DOWN_WS          168
%define LD_MHC_UP_WQ            176         ; u64 q4[8192, 256]
%define LD_MHC_UP_WS            184
%define LD_MHC_INJECT           192         ; u64 f32[4, 8192]

; Sparse MoE + Shared Expert
%define LD_MOE_ROUTER           200         ; u64 f32[256, 2048]
%define LD_MOE_GATE_UP_WQ       208         ; u64 q4[256, 1024, 2048]
%define LD_MOE_GATE_UP_WS       216
%define LD_MOE_DOWN_WQ          224         ; u64 q4[256, 2048, 512]
%define LD_MOE_DOWN_WS          232
%define LD_SH_GATE_UP_WQ        240         ; u64 q4[1024, 2048] (concat gate+up)
%define LD_SH_GATE_UP_WS        248
%define LD_SH_DOWN_WQ           256         ; u64 q4[2048, 512]
%define LD_SH_DOWN_WS           264
%define LD_SH_GATE_W            272         ; u64 f32[2048] (shared_expert_gate)
%define LD_SIZE                 288

; --- PLE GPU Weights Descriptor (80 bytes, at GPU_SLAB + Q4H_OFF_PLE_GPU) ---
%define PLE_GPU_KEY_WQ          0           ; q4[8192, 2048]
%define PLE_GPU_KEY_WS          8
%define PLE_GPU_VAL_WQ          16          ; q4[2048, 2048]
%define PLE_GPU_VAL_WS          24
%define PLE_GPU_NORM_KEY        32          ; f32[8192]
%define PLE_GPU_NORM_Q          40          ; f32[8192]
%define PLE_GPU_NORM_CONV       48          ; f32[8192]
%define PLE_GPU_CONV1D          56          ; f32[8192, 4]
%define PLE_GPU_DESC_SIZE       64

; --- Final Hyper-Connection Mixer Descriptor (40 bytes, at GPU_SLAB + Q4H_OFF_FINAL_HC) ---
%define FHC_NORM                0           ; f32[8192]
%define FHC_DOWN_WQ             8           ; q4[256, 8192]
%define FHC_DOWN_WS             16
%define FHC_UP_WQ               24          ; q4[8192, 256]
%define FHC_UP_WS               32
%define FHC_DESC_SIZE           40

; --- QSA Sparse Indexer Descriptor (32 bytes, at GPU_SLAB + LD_ATTN_A7) ---
%define QSA_IDX_QK_WQ           0           ; q4[640, 2048]
%define QSA_IDX_QK_WS           8
%define QSA_IDX_Q_LN            16          ; f32[128]
%define QSA_IDX_K_LN            24          ; f32[128]
%define QSA_IDX_DESC_SIZE       32

; --- Host-mmap PLE Table Header (512 bytes, separate file qwen4-ple.bin) ---
%define PLEH_MAGIC              0           ; u32 "PLE4"
%define PLEH_VERSION            4           ; u32 1
%define PLEH_NGRAM_SIZE         8           ; u32 3
%define PLEH_HEADS_PER_NGRAM    12          ; u32 8
%define PLEH_NGRAM_HEADS        16          ; u32 16
%define PLEH_HEAD_DIM           20          ; u32 128
%define PLEH_EOS_ID             24          ; u32 248044
%define PLEH_RESERVED           28          ; u32 0
%define PLEH_MULTIPLIERS        32          ; u64[3] (24 bytes)
%define PLEH_VOCAB_SIZES        64          ; u64[16] (128 bytes)
%define PLEH_OFFSETS            192         ; u64[16] (128 bytes)
%define PLEH_TABLE_OFF          320         ; u64 offset to FP16 table [total_rows, 128]
