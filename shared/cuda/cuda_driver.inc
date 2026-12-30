; ============================================================================
; cuda_driver.inc — CUDA Driver API constants & CudaRuntime struct layout
; Pure x86-64 NASM (links directly against libcuda.so.1, zero C / zero nvcc)
; ============================================================================

%ifndef SHARED_CUDA_DRIVER_INC
%define SHARED_CUDA_DRIVER_INC

%define CUDA_SUCCESS            0
%define PF_MAX_B                8192
%ifdef PREFILL_WIDE
%define PF_WINDOWS              4
%else
%define PF_WINDOWS              2
%endif
%define QUANT_BM_MAX_ROWS       (65535 * 65535)

; --- Q4_0 Split Block Format (block size = 32) ---
; W_q: [M * (K / 2)] bytes   — 16 bytes per 32-weight block (unsigned 4-bit nibbles, q - 8)
; W_s: [M * (K / 32)] uint16 — IEEE-754 FP16 scale per 32-weight block
%define Q4_BLOCK_SIZE           32
%define Q4_BYTES_PER_BLOCK      16
%define Q4_SCALE_BYTES          2

; --- CudaRuntime struct (192 bytes) ---
%define CU_RT_DEVICE            0       ; int32 CUdevice
%define CU_RT_CTX               8       ; CUcontext (void*)
%define CU_RT_MODULE            16      ; CUmodule (void*)
%define CU_RT_FN_GEMV_Q4        24      ; CUfunction (FP32 baseline)
%define CU_RT_FN_QUANT_Q8       32      ; CUfunction (quantize_q8_0)
%define CU_RT_FN_GEMV_DP4A      40      ; CUfunction (gemv_q4_0_dp4a)
%define CU_RT_DEV_NAME          48      ; char[128]
%define CU_RT_SIZE              192

; --- Kernel Launch Config struct (48 bytes) ---
%define LAUNCH_GRID_X           0       ; uint32
%define LAUNCH_GRID_Y           4       ; uint32
%define LAUNCH_GRID_Z           8       ; uint32
%define LAUNCH_BLOCK_X          12      ; uint32
%define LAUNCH_BLOCK_Y          16      ; uint32
%define LAUNCH_BLOCK_Z          20      ; uint32
%define LAUNCH_SHARED_BYTES     24      ; uint32
%define LAUNCH_PARAMS_PTR       32      ; void**
%define LAUNCH_STREAM           40      ; CUstream (0 = default stream)
%define LAUNCH_CFG_SIZE         48

%endif
