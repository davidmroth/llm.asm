; ============================================================================
; bench_gemv.asm — Pure x86-64 NASM host + embedded PTX Q4_0 GEMV harness
;
; Vertical slice for Qwen4 on RTX 3090 (sm_86):
;   1. Initializes GPU via libcuda.so.1 (zero C, zero nvcc)
;   2. Loads embedded kernels/gemv_q4_0.ptx via cuModuleLoadData
;   3. Verifies GPU output against exact CPU Q4_0 reference (M=64, K=256)
;   4. Benchmarks GDDR6X memory bandwidth (M=16384, K=4096, 37.83 MB/call)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cuda_driver.inc"

extern sys_mmap_anon
extern sys_munmap
extern sys_clock_ns
extern sys_exit_group
extern write_cstr
extern write_u64
extern write_f64_2dp

extern cuda_init_device
extern cuda_load_ptx_module
extern cuda_get_function
extern cuda_alloc
extern cuda_free
extern cuda_htod
extern cuda_dtoh
extern cuda_launch
extern cuda_sync

; --- Self-test dimensions ---
%define TEST_M              64
%define TEST_K              256
%define TEST_NB             (TEST_K / 32)
%define TEST_WQ_BYTES       (TEST_M * TEST_K / 2)
%define TEST_WS_BYTES       (TEST_M * TEST_NB * 2)
%define TEST_X_BYTES        (TEST_K * 4)
%define TEST_Y_BYTES        (TEST_M * 4)

; --- Benchmark dimensions (37.83 MB/call — exceeds 3090 6 MiB L2 cache) ---
%define BENCH_M             16384
%define BENCH_K             4096
%define BENCH_NB            (BENCH_K / 32)
%define BENCH_WQ_BYTES      (BENCH_M * BENCH_K / 2)
%define BENCH_WS_BYTES      (BENCH_M * BENCH_NB * 2)
%define BENCH_X_BYTES       (BENCH_K * 4)
%define BENCH_Y_BYTES       (BENCH_M * 4)
%define BENCH_TOTAL_BYTES   (BENCH_WQ_BYTES + BENCH_WS_BYTES + BENCH_X_BYTES + BENCH_Y_BYTES)
%define BENCH_WARMUP        10
%define BENCH_ITERS         200

section .rodata

ptx_gemv_q4_0:
    incbin "kernels/gemv_q4_0.ptx"
    db 0

fn_name_gemv:       db "gemv_q4_0", 0
fn_name_quant:      db "quantize_q8_0", 0
fn_name_dp4a:       db "gemv_q4_0_dp4a", 0

msg_banner:         db "=== llm.asm Qwen4 CUDA/PTX Vertical Slice (Pure NASM + sm_86 PTX) ===", 10, 0
msg_gpu:            db "GPU 0: ", 0
msg_ptx_ok:         db "PTX module loaded: gemv_q4_0, quantize_q8_0, gemv_q4_0_dp4a", 10, 0
msg_test_hdr:       db "[1/3] Self-test FP32 Q4_0     (M=64, K=256 vs CPU ref): ", 0
msg_test_dp4a_hdr:  db "[2/3] Self-test dp4a Q4_0xQ8  (M=64, K=256 vs CPU ref): ", 0
msg_test_pass:      db "PASS (max_abs_err = ", 0
msg_test_fail:      db "FAIL (max_abs_err = ", 0
msg_test_tail:      db " * 1e-6)", 10, 0
msg_test_tail_raw:  db ")", 10, 0
msg_bench_hdr:      db "[3/3] Bandwidth benchmark (M=16384, K=4096, 37.83 MB/iter, 200 iters):", 10, 0
msg_bench_fp32:     db "      FP32 unpack  : ", 0
msg_bench_dp4a:     db "      Ampere dp4a  : ", 0
msg_bench_mid:      db " us/call  |  ", 0
msg_bench_bw_u:     db " GB/s", 10, 0
msg_nl:             db 10, 0

align 8
f32_neg8:           dd -8.0
f32_scale_x:        dd 0.125
f32_err_tol:        dd 0.001
f32_dp4a_tol:       dd 0.25
f64_1e6:            dq 1000000.0
f64_1e3:            dq 1000.0
f64_bench_iters:    dq 200.0
f64_bench_bytes:    dq 37830656.0       ; 33554432 + 4194304 + 16384 + 65536

; Table of 8 exact normal FP16 scales in [-0.5, +0.5]
align 16
fp16_scale_lut:     dw 0x3400, 0x3000, 0x3800, 0x2C00, 0xB400, 0xB000, 0x3600, 0x2E00

section .bss
align 16
g_rt:               resb CU_RT_SIZE
g_launch:           resb LAUNCH_CFG_SIZE

; Kernel argument storage (must have stable addresses for void* params[])
g_arg_wq:           resq 1
g_arg_ws:           resq 1
g_arg_x:            resq 1
g_arg_xq:           resq 1
g_arg_xmeta:        resq 1
g_arg_y:            resq 1
g_arg_m:            resd 1
g_arg_nb:           resd 1
g_params:           resq 7

section .text
global _start

; ----------------------------------------------------------------------------
; float fp16_to_f32_scalar(uint16 h)
; Converts a normal/zero IEEE-754 FP16 value in edi to FP32 in xmm0.
; ----------------------------------------------------------------------------
fp16_to_f32_scalar:
    mov     eax, edi
    and     eax, 0x7FFF
    jz      .zero
    mov     ecx, edi
    and     ecx, 0x8000
    shl     ecx, 16             ; sign bit -> bit 31
    mov     edx, eax
    shr     edx, 10             ; 5-bit exponent
    add     edx, 112            ; 127 - 15 bias adjust
    shl     edx, 23
    and     eax, 0x03FF         ; 10-bit mantissa
    shl     eax, 13
    or      eax, edx
    or      eax, ecx
    movd    xmm0, eax
    ret
.zero:
    xorps   xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void fill_test_data(uint8 *wq, uint16 *ws, float *x, uint32 m, uint32 k)
; Deterministic xorshift64 generator for Q4_0 weights, FP16 scales, and x.
; ----------------------------------------------------------------------------
fill_test_data:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12, rdi            ; wq
    mov     r13, rsi            ; ws
    mov     r14, rdx            ; x
    mov     r15d, ecx           ; m
    mov     ebx, r8d            ; k

    ; Fill W_q: m * (k / 2) bytes with xorshift64
    mov     eax, ebx
    shr     eax, 1
    imul    rax, r15            ; total wq bytes
    mov     rcx, rax
    mov     rdx, 0x123456789ABCDEF1 ; seed
    xor     r8, r8
.wq_lp:
    cmp     r8, rcx
    jge     .ws_init
    mov     r9, rdx
    shl     r9, 13
    xor     rdx, r9
    mov     r9, rdx
    shr     r9, 7
    xor     rdx, r9
    mov     r9, rdx
    shl     r9, 17
    xor     rdx, r9
    mov     [r12 + r8], dl
    inc     r8
    jmp     .wq_lp

.ws_init:
    ; Fill W_s: m * (k / 32) fp16 scales from fp16_scale_lut
    mov     eax, ebx
    shr     eax, 5
    imul    rax, r15            ; total blocks
    mov     rcx, rax
    lea     r10, [rel fp16_scale_lut]
    xor     r8, r8
.ws_lp:
    cmp     r8, rcx
    jge     .x_init
    mov     r9, r8
    and     r9, 7
    movzx   eax, word [r10 + r9 * 2]
    mov     [r13 + r8 * 2], ax
    inc     r8
    jmp     .ws_lp

.x_init:
    ; Fill x[0..k-1]: ((i & 15) - 8) * 0.125f
    xor     r8d, r8d
    movss   xmm1, [rel f32_scale_x]
.x_lp:
    cmp     r8d, ebx
    jge     .done
    mov     eax, r8d
    and     eax, 15
    sub     eax, 8
    cvtsi2ss xmm0, eax
    mulss   xmm0, xmm1
    movss   [r14 + r8 * 4], xmm0
    inc     r8d
    jmp     .x_lp

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void cpu_gemv_q4_0(const uint8 *wq, const uint16 *ws, const float *x,
;                    float *y, uint32 m, uint32 nb)
; Exact scalar CPU reference for Q4_0 GEMV self-test verification.
; ----------------------------------------------------------------------------
cpu_gemv_q4_0:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     r12, rdi            ; wq
    mov     r13, rsi            ; ws
    mov     r14, rdx            ; x
    mov     r15, rcx            ; y
    mov     ebx, r8d            ; m
    mov     ebp, r9d            ; nb

    xor     r8d, r8d            ; row = 0
.row_lp:
    cmp     r8d, ebx
    jge     .done
    xorps   xmm6, xmm6          ; row_acc = 0.0

    xor     r9d, r9d            ; blk = 0
.blk_lp:
    cmp     r9d, ebp
    jge     .row_store

    ; blk_idx = row * nb + blk
    mov     eax, r8d
    imul    eax, ebp
    add     eax, r9d            ; r10 = blk_idx
    mov     r10d, eax

    ; scale = fp16_to_f32_scalar(ws[blk_idx])
    movzx   edi, word [r13 + r10 * 2]
    call    fp16_to_f32_scalar
    movaps  xmm5, xmm0          ; xmm5 = scale

    ; wq_blk = wq + blk_idx * 16, x_blk = x + blk * 32
    shl     r10, 4
    lea     rdi, [r12 + r10]    ; wq_blk
    mov     rax, r9
    shl     rax, 7              ; blk * 32 * 4
    lea     rsi, [r14 + rax]    ; x_blk

    xorps   xmm4, xmm4          ; blk_dot = 0.0
    xor     ecx, ecx            ; b = 0..15 (2 weights per byte)
.byte_lp:
    cmp     ecx, 16
    jge     .blk_acc
    movzx   eax, byte [rdi + rcx]

    ; Low nibble -> weight 2*b
    mov     edx, eax
    and     edx, 15
    sub     edx, 8
    cvtsi2ss xmm0, edx
    mulss   xmm0, [rsi + rcx * 8]
    addss   xmm4, xmm0

    ; High nibble -> weight 2*b + 1
    shr     eax, 4
    sub     eax, 8
    cvtsi2ss xmm0, eax
    mulss   xmm0, [rsi + rcx * 8 + 4]
    addss   xmm4, xmm0

    inc     ecx
    jmp     .byte_lp

.blk_acc:
    mulss   xmm4, xmm5
    addss   xmm6, xmm4
    inc     r9d
    jmp     .blk_lp

.row_store:
    movss   [r15 + r8 * 4], xmm6
    inc     r8d
    jmp     .row_lp

.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void launch_gemv_q4_0(CUdeviceptr d_wq, CUdeviceptr d_ws, CUdeviceptr d_x,
;                       CUdeviceptr d_y, uint32 m, uint32 nb)
; Populates LaunchConfig & kernelParams and dispatches gemv_q4_0.
; ----------------------------------------------------------------------------
launch_gemv_q4_0:
    mov     [rel g_arg_wq], rdi
    mov     [rel g_arg_ws], rsi
    mov     [rel g_arg_x],  rdx
    mov     [rel g_arg_y],  rcx
    mov     [rel g_arg_m],  r8d
    mov     [rel g_arg_nb], r9d

    lea     rax, [rel g_arg_wq]
    mov     [rel g_params + 0], rax
    lea     rax, [rel g_arg_ws]
    mov     [rel g_params + 8], rax
    lea     rax, [rel g_arg_x]
    mov     [rel g_params + 16], rax
    lea     rax, [rel g_arg_y]
    mov     [rel g_params + 24], rax
    lea     rax, [rel g_arg_m]
    mov     [rel g_params + 32], rax
    lea     rax, [rel g_arg_nb]
    mov     [rel g_params + 40], rax

    ; gridX = (m + 3) / 4, gridY = 1, gridZ = 1
    lea     eax, [r8d + 3]
    shr     eax, 2
    lea     rsi, [rel g_launch]
    mov     [rsi + LAUNCH_GRID_X], eax
    mov     dword [rsi + LAUNCH_GRID_Y], 1
    mov     dword [rsi + LAUNCH_GRID_Z], 1
    mov     dword [rsi + LAUNCH_BLOCK_X], 32
    mov     dword [rsi + LAUNCH_BLOCK_Y], 4
    mov     dword [rsi + LAUNCH_BLOCK_Z], 1
    mov     dword [rsi + LAUNCH_SHARED_BYTES], 0
    lea     rax, [rel g_params]
    mov     [rsi + LAUNCH_PARAMS_PTR], rax

    mov     rdi, [rel g_rt + CU_RT_FN_GEMV_Q4]
    jmp     cuda_launch         ; tail call

; ----------------------------------------------------------------------------
; void launch_quantize_q8_0(CUdeviceptr d_x, CUdeviceptr d_xq,
;                           CUdeviceptr d_xmeta, uint32 nb)
; ----------------------------------------------------------------------------
launch_quantize_q8_0:
    mov     [rel g_arg_x],     rdi
    mov     [rel g_arg_xq],    rsi
    mov     [rel g_arg_xmeta], rdx

    lea     rax, [rel g_arg_x]
    mov     [rel g_params + 0], rax
    lea     rax, [rel g_arg_xq]
    mov     [rel g_params + 8], rax
    lea     rax, [rel g_arg_xmeta]
    mov     [rel g_params + 16], rax

    lea     rsi, [rel g_launch]
    mov     [rsi + LAUNCH_GRID_X], ecx
    mov     dword [rsi + LAUNCH_GRID_Y], 1
    mov     dword [rsi + LAUNCH_GRID_Z], 1
    mov     dword [rsi + LAUNCH_BLOCK_X], 32
    mov     dword [rsi + LAUNCH_BLOCK_Y], 1
    mov     dword [rsi + LAUNCH_BLOCK_Z], 1
    mov     dword [rsi + LAUNCH_SHARED_BYTES], 0
    lea     rax, [rel g_params]
    mov     [rsi + LAUNCH_PARAMS_PTR], rax

    mov     rdi, [rel g_rt + CU_RT_FN_QUANT_Q8]
    jmp     cuda_launch

; ----------------------------------------------------------------------------
; void launch_gemv_dp4a(CUdeviceptr d_wq, CUdeviceptr d_ws, CUdeviceptr d_xq,
;                       CUdeviceptr d_xmeta, CUdeviceptr d_y, uint32 m, uint32 nb)
; 7th arg (nb) is passed in [rsp+8] on entry.
; ----------------------------------------------------------------------------
launch_gemv_dp4a:
    mov     [rel g_arg_wq],    rdi
    mov     [rel g_arg_ws],    rsi
    mov     [rel g_arg_xq],    rdx
    mov     [rel g_arg_xmeta], rcx
    mov     [rel g_arg_y],     r8
    mov     [rel g_arg_m],     r9d
    mov     eax, [rsp + 8]
    mov     [rel g_arg_nb],    eax

    lea     rax, [rel g_arg_wq]
    mov     [rel g_params + 0], rax
    lea     rax, [rel g_arg_ws]
    mov     [rel g_params + 8], rax
    lea     rax, [rel g_arg_xq]
    mov     [rel g_params + 16], rax
    lea     rax, [rel g_arg_xmeta]
    mov     [rel g_params + 24], rax
    lea     rax, [rel g_arg_y]
    mov     [rel g_params + 32], rax
    lea     rax, [rel g_arg_m]
    mov     [rel g_params + 40], rax
    lea     rax, [rel g_arg_nb]
    mov     [rel g_params + 48], rax

    lea     eax, [r9d + 3]
    shr     eax, 2
    lea     rsi, [rel g_launch]
    mov     [rsi + LAUNCH_GRID_X], eax
    mov     dword [rsi + LAUNCH_GRID_Y], 1
    mov     dword [rsi + LAUNCH_GRID_Z], 1
    mov     dword [rsi + LAUNCH_BLOCK_X], 32
    mov     dword [rsi + LAUNCH_BLOCK_Y], 4
    mov     dword [rsi + LAUNCH_BLOCK_Z], 1
    mov     dword [rsi + LAUNCH_SHARED_BYTES], 0
    lea     rax, [rel g_params]
    mov     [rsi + LAUNCH_PARAMS_PTR], rax

    mov     rdi, [rel g_rt + CU_RT_FN_GEMV_DP4A]
    jmp     cuda_launch

; ----------------------------------------------------------------------------
; void run_self_test(void)
; Runs M=64, K=256 on CPU & GPU and asserts max_abs_err < 1e-3.
; ----------------------------------------------------------------------------
run_self_test:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48             ; [rsp+0]=h_buf, [rsp+8]=d_wq, [rsp+16]=d_ws, [rsp+24]=d_x, [rsp+32]=d_y (16B aligned)

    mov     edi, 1
    lea     rsi, [rel msg_test_hdr]
    call    write_cstr

    ; Host arena: wq + ws + x + y_gpu + y_ref
    mov     rdi, TEST_WQ_BYTES + TEST_WS_BYTES + TEST_X_BYTES + TEST_Y_BYTES * 2
    call    sys_mmap_anon
    mov     [rsp + 0], rax
    mov     r12, rax                                    ; h_wq
    lea     r13, [r12 + TEST_WQ_BYTES]                  ; h_ws
    lea     r14, [r13 + TEST_WS_BYTES]                  ; h_x
    lea     r15, [r14 + TEST_X_BYTES]                   ; h_y_gpu
    lea     rbx, [r15 + TEST_Y_BYTES]                   ; h_y_ref

    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, TEST_M
    mov     r8d, TEST_K
    call    fill_test_data

    ; CPU reference
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, rbx
    mov     r8d, TEST_M
    mov     r9d, TEST_NB
    call    cpu_gemv_q4_0

    ; Device allocations & uploads
    mov     rdi, TEST_WQ_BYTES
    call    cuda_alloc
    mov     [rsp + 8], rax
    mov     rdi, rax
    mov     rsi, r12
    mov     rdx, TEST_WQ_BYTES
    call    cuda_htod

    mov     rdi, TEST_WS_BYTES
    call    cuda_alloc
    mov     [rsp + 16], rax
    mov     rdi, rax
    mov     rsi, r13
    mov     rdx, TEST_WS_BYTES
    call    cuda_htod

    mov     rdi, TEST_X_BYTES
    call    cuda_alloc
    mov     [rsp + 24], rax
    mov     rdi, rax
    mov     rsi, r14
    mov     rdx, TEST_X_BYTES
    call    cuda_htod

    mov     rdi, TEST_Y_BYTES
    call    cuda_alloc
    mov     [rsp + 32], rax

    ; --- [1/3] Test FP32 Q4_0 kernel ---
    mov     rdi, [rsp + 8]
    mov     rsi, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     rcx, [rsp + 32]
    mov     r8d, TEST_M
    mov     r9d, TEST_NB
    call    launch_gemv_q4_0
    call    cuda_sync

    mov     rdi, r15
    mov     rsi, [rsp + 32]
    mov     rdx, TEST_Y_BYTES
    call    cuda_dtoh

    xorps   xmm6, xmm6
    xor     ecx, ecx
.cmp_lp:
    cmp     ecx, TEST_M
    jge     .cmp_done
    movss   xmm0, [r15 + rcx * 4]
    subss   xmm0, [rbx + rcx * 4]
    movd    eax, xmm0
    and     eax, 0x7FFFFFFF
    movd    xmm0, eax
    maxss   xmm6, xmm0
    inc     ecx
    jmp     .cmp_lp

.cmp_done:
    cvtss2sd xmm0, xmm6
    mulsd   xmm0, [rel f64_1e6]
    sub     rsp, 16
    movsd   [rsp], xmm0

    ucomiss xmm6, [rel f32_err_tol]
    ja      .failed

    mov     edi, 1
    lea     rsi, [rel msg_test_pass]
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_test_tail]
    call    write_cstr
    add     rsp, 16

    ; --- [2/3] Test quantize_q8_0 + gemv_q4_0_dp4a ---
    mov     edi, 1
    lea     rsi, [rel msg_test_dp4a_hdr]
    call    write_cstr

    sub     rsp, 16             ; [rsp+0]=d_xq, [rsp+8]=d_xmeta
    mov     rdi, TEST_K
    call    cuda_alloc
    mov     [rsp + 0], rax
    mov     rdi, TEST_NB * 8
    call    cuda_alloc
    mov     [rsp + 8], rax

    ; quantize_q8_0(d_x, d_xq, d_xmeta, TEST_NB)
    mov     rdi, [rsp + 16 + 24]
    mov     rsi, [rsp + 0]
    mov     rdx, [rsp + 8]
    mov     ecx, TEST_NB
    call    launch_quantize_q8_0

    ; gemv_q4_0_dp4a(d_wq, d_ws, d_xq, d_xmeta, d_y, TEST_M, TEST_NB)
    mov     rdi, [rsp + 16 + 8]
    mov     rsi, [rsp + 16 + 16]
    mov     rdx, [rsp + 0]
    mov     rcx, [rsp + 8]
    mov     r8,  [rsp + 16 + 32]
    mov     r9d, TEST_M
    sub     rsp, 16
    mov     dword [rsp], TEST_NB
    call    launch_gemv_dp4a
    add     rsp, 16
    call    cuda_sync

    mov     rdi, r15
    mov     rsi, [rsp + 16 + 32]
    mov     rdx, TEST_Y_BYTES
    call    cuda_dtoh

    mov     rdi, [rsp + 0]
    call    cuda_free
    mov     rdi, [rsp + 8]
    call    cuda_free
    add     rsp, 16

    xorps   xmm6, xmm6
    xor     ecx, ecx
.cmp2_lp:
    cmp     ecx, TEST_M
    jge     .cmp2_done
    movss   xmm0, [r15 + rcx * 4]
    subss   xmm0, [rbx + rcx * 4]
    movd    eax, xmm0
    and     eax, 0x7FFFFFFF
    movd    xmm0, eax
    maxss   xmm6, xmm0
    inc     ecx
    jmp     .cmp2_lp

.cmp2_done:
    ; Cleanup GPU & host buffers
    mov     rdi, [rsp + 8]
    call    cuda_free
    mov     rdi, [rsp + 16]
    call    cuda_free
    mov     rdi, [rsp + 24]
    call    cuda_free
    mov     rdi, [rsp + 32]
    call    cuda_free
    mov     rdi, [rsp + 0]
    mov     rsi, TEST_WQ_BYTES + TEST_WS_BYTES + TEST_X_BYTES + TEST_Y_BYTES * 2
    call    sys_munmap

    cvtss2sd xmm0, xmm6
    sub     rsp, 16
    movsd   [rsp], xmm0

    ucomiss xmm6, [rel f32_dp4a_tol]
    ja      .failed_dp4a

    mov     edi, 1
    lea     rsi, [rel msg_test_pass]
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_test_tail_raw]
    call    write_cstr

    add     rsp, 16
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.failed_dp4a:
    mov     edi, 1
    lea     rsi, [rel msg_test_fail]
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_test_tail_raw]
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group

.failed:
    mov     edi, 1
    lea     rsi, [rel msg_test_fail]
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_test_tail]
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group

; ----------------------------------------------------------------------------
; void print_bench_line(const char *label, uint64 elapsed_ns)
; ----------------------------------------------------------------------------
print_bench_line:
    push    rbx
    sub     rsp, 32             ; [rsp+0]=avg_us, [rsp+8]=bw_gbs (16B aligned)
    mov     rbx, rdi

    cvtsi2sd xmm1, rsi          ; elapsed_ns
    movsd   xmm2, [rel f64_bench_iters]
    movsd   xmm0, xmm1
    divsd   xmm0, xmm2
    divsd   xmm0, [rel f64_1e3] ; avg_us
    movsd   [rsp + 0], xmm0

    movsd   xmm3, [rel f64_bench_bytes]
    mulsd   xmm3, xmm2
    divsd   xmm3, xmm1          ; GB/s
    movsd   [rsp + 8], xmm3

    mov     edi, 1
    mov     rsi, rbx
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp + 0]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_bench_mid]
    call    write_cstr
    mov     edi, 1
    movsd   xmm0, [rsp + 8]
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_bench_bw_u]
    call    write_cstr

    add     rsp, 32
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void run_bandwidth_bench(void)
; Benchmarks FP32 unpack vs Ampere dp4a on M=16384, K=4096 (37.83 MB/call).
; ----------------------------------------------------------------------------
run_bandwidth_bench:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48             ; [rsp+0]=d_wq, [rsp+8]=d_ws, [rsp+16]=d_x, [rsp+24]=d_xq, [rsp+32]=d_xmeta, r12=d_y

    mov     edi, 1
    lea     rsi, [rel msg_bench_hdr]
    call    write_cstr

    mov     rdi, BENCH_WQ_BYTES
    call    cuda_alloc
    mov     [rsp + 0], rax

    mov     rdi, BENCH_WS_BYTES
    call    cuda_alloc
    mov     [rsp + 8], rax

    mov     rdi, BENCH_X_BYTES
    call    cuda_alloc
    mov     [rsp + 16], rax

    mov     rdi, BENCH_K
    call    cuda_alloc
    mov     [rsp + 24], rax

    mov     rdi, BENCH_NB * 8
    call    cuda_alloc
    mov     [rsp + 32], rax

    mov     rdi, BENCH_Y_BYTES
    call    cuda_alloc
    mov     r12, rax

    ; --- A. Baseline FP32 unpack GEMV ---
    mov     ebx, BENCH_WARMUP
.warm_fp32:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 16]
    mov     rcx, r12
    mov     r8d, BENCH_M
    mov     r9d, BENCH_NB
    call    launch_gemv_q4_0
    dec     ebx
    jnz     .warm_fp32
    call    cuda_sync

    call    sys_clock_ns
    mov     r13, rax
    mov     ebx, BENCH_ITERS
.bench_fp32:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 16]
    mov     rcx, r12
    mov     r8d, BENCH_M
    mov     r9d, BENCH_NB
    call    launch_gemv_q4_0
    dec     ebx
    jnz     .bench_fp32
    call    cuda_sync
    call    sys_clock_ns
    sub     rax, r13

    lea     rdi, [rel msg_bench_fp32]
    mov     rsi, rax
    call    print_bench_line

    ; --- B. Optimized Ampere dp4a GEMV (including quantize_q8_0 each iter) ---
    mov     ebx, BENCH_WARMUP
.warm_dp4a:
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    mov     rdx, [rsp + 32]
    mov     ecx, BENCH_NB
    call    launch_quantize_q8_0
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 24]
    mov     rcx, [rsp + 32]
    mov     r8,  r12
    mov     r9d, BENCH_M
    sub     rsp, 16
    mov     dword [rsp], BENCH_NB
    call    launch_gemv_dp4a
    add     rsp, 16
    dec     ebx
    jnz     .warm_dp4a
    call    cuda_sync

    call    sys_clock_ns
    mov     r13, rax
    mov     ebx, BENCH_ITERS
.bench_dp4a:
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    mov     rdx, [rsp + 32]
    mov     ecx, BENCH_NB
    call    launch_quantize_q8_0
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 24]
    mov     rcx, [rsp + 32]
    mov     r8,  r12
    mov     r9d, BENCH_M
    sub     rsp, 16
    mov     dword [rsp], BENCH_NB
    call    launch_gemv_dp4a
    add     rsp, 16
    dec     ebx
    jnz     .bench_dp4a
    call    cuda_sync
    call    sys_clock_ns
    sub     rax, r13

    lea     rdi, [rel msg_bench_dp4a]
    mov     rsi, rax
    call    print_bench_line

    ; Free GPU memory
    mov     rdi, [rsp + 0]
    call    cuda_free
    mov     rdi, [rsp + 8]
    call    cuda_free
    mov     rdi, [rsp + 16]
    call    cuda_free
    mov     rdi, [rsp + 24]
    call    cuda_free
    mov     rdi, [rsp + 32]
    call    cuda_free
    mov     rdi, r12
    call    cuda_free

    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; _start — Entry point (SysV AMD64: rsp is 16-byte aligned on entry)
; ----------------------------------------------------------------------------
_start:
    mov     edi, 1
    lea     rsi, [rel msg_banner]
    call    write_cstr

    ; 1. Init GPU 0 via libcuda.so.1
    lea     rdi, [rel g_rt]
    xor     esi, esi
    call    cuda_init_device

    mov     edi, 1
    lea     rsi, [rel msg_gpu]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel g_rt + CU_RT_DEV_NAME]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

    ; 2. Load embedded PTX module & resolve all 3 kernels
    lea     rdi, [rel g_rt]
    lea     rsi, [rel ptx_gemv_q4_0]
    call    cuda_load_ptx_module

    lea     rdi, [rel g_rt]
    lea     rsi, [rel fn_name_gemv]
    call    cuda_get_function
    mov     [rel g_rt + CU_RT_FN_GEMV_Q4], rax

    lea     rdi, [rel g_rt]
    lea     rsi, [rel fn_name_quant]
    call    cuda_get_function
    mov     [rel g_rt + CU_RT_FN_QUANT_Q8], rax

    lea     rdi, [rel g_rt]
    lea     rsi, [rel fn_name_dp4a]
    call    cuda_get_function
    mov     [rel g_rt + CU_RT_FN_GEMV_DP4A], rax

    mov     edi, 1
    lea     rsi, [rel msg_ptx_ok]
    call    write_cstr

    ; 3. Correctness self-test
    call    run_self_test

    ; 4. GDDR6X bandwidth benchmark
    call    run_bandwidth_bench

    xor     edi, edi
    call    sys_exit_group
