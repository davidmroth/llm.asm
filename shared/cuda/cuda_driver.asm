; ============================================================================
; cuda_driver.asm — Pure NASM wrapper around NVIDIA CUDA Driver API (libcuda)
; Single responsibility: device/context lifecycle, PTX loading, memory & launch
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cuda_driver.inc"

extern sys_write_all
extern sys_exit_group
extern write_cstr
extern write_u64

; --- NVIDIA CUDA Driver API symbols (from libcuda.so.1) ---
extern cuInit
extern cuDeviceGet
extern cuDeviceGetName
extern cuCtxCreate_v2
extern cuModuleLoadDataEx
extern cuModuleGetFunction
extern cuMemAlloc_v2
extern cuMemGetInfo_v2
extern cuMemFree_v2
extern cuMemsetD8_v2
extern cuMemsetD8Async
extern cuMemHostRegister_v2
extern cuMemHostUnregister
extern cuMemHostAlloc
extern cuMemcpyHtoD_v2
extern cuMemcpyDtoH_v2
extern cuMemcpyHtoDAsync_v2
extern cuMemcpyDtoHAsync_v2
extern cuLaunchKernel
extern cuLaunchCooperativeKernel
extern cuCtxSynchronize
extern cuStreamCreate
extern cuStreamSynchronize
extern cuStreamBeginCapture_v2
extern cuStreamEndCapture
extern cuGraphInstantiate_v2
extern cuGraphLaunch
extern cuGetErrorName
extern cuGetErrorString
extern getenv

section .rodata
err_prefix:         db "[CUDA ERROR] ", 0
err_code_sep:       db " failed with CUresult=", 0
err_nl:             db 10, 0

op_cuInit:          db "cuInit", 0
op_cuDeviceGet:     db "cuDeviceGet", 0
op_cuDeviceGetName: db "cuDeviceGetName", 0
op_cuCtxCreate:     db "cuCtxCreate_v2", 0
op_cuModuleLoad:    db "cuModuleLoadDataEx", 0
err_jit_log:        db "[PTX JIT LOG]", 10, 0
op_cuModuleGetFn:   db "cuModuleGetFunction", 0
op_cuMemAlloc:      db "cuMemAlloc_v2", 0
op_cuMemGetInfo:    db "cuMemGetInfo_v2", 0
op_cuMemFree:       db "cuMemFree_v2", 0
op_cuMemsetD8:      db "cuMemsetD8_v2", 0
op_cuMemsetD8A:     db "cuMemsetD8Async", 0
op_cuHostReg:       db "cuMemHostRegister_v2", 0
op_cuHostUnreg:     db "cuMemHostUnregister", 0
op_cuMemcpyHtoD:    db "cuMemcpyHtoD_v2", 0
op_cuMemcpyDtoH:    db "cuMemcpyDtoH_v2", 0
op_cuMemcpyHtoDA:   db "cuMemcpyHtoDAsync_v2", 0
op_cuMemcpyDtoHA:   db "cuMemcpyDtoHAsync_v2", 0
op_cuLaunchKernel:  db "cuLaunchKernel", 0
op_cuLaunchCoop:    db "cuLaunchCooperativeKernel", 0
op_cuCtxSync:       db "cuCtxSynchronize", 0
op_cuStreamCreate:  db "cuStreamCreate", 0
op_cuStreamSync:    db "cuStreamSynchronize", 0
op_cuBeginCap:      db "cuStreamBeginCapture_v2", 0
op_cuEndCap:        db "cuStreamEndCapture", 0
op_cuGraphInst:     db "cuGraphInstantiate_v2", 0
op_cuGraphLaunch:   db "cuGraphLaunch", 0
op_cuGraph:         db "cuGraphLaunch", 0
unknown_kernel:     db "unknown_kernel", 0
err_name_sep:       db " ", 0
err_detail_hdr:     db "[CUDA CRASH] ", 0
err_kernel:         db " kernel=", 0
err_grid:           db " grid=", 0
err_block:          db " block=", 0
err_layer:          db " layer=", 0
err_pos:            db " pos=", 0
err_token:          db " token=", 0
err_kind:           db " kind=", 0
err_ring:           db "[CUDA CRASH] recent ", 0
err_x:              db "x", 0
env_sync_each:      db "ASM_CUDA_SYNC_EACH", 0
env_trace:          db "ASM_CUDA_TRACE", 0
trace_launch:       db "[CUDA TRACE] ", 0

section .bss
align 16
jit_err_buf:        resb 4096
crash_err_name:     resq 1
crash_err_text:     resq 1
crash_last_error:   resd 1
crash_name_count:   resd 1
crash_ring_idx:     resd 1
crash_layer:        resd 1
crash_pos:          resd 1
crash_token:        resd 1
crash_sync_each:    resb 1
crash_trace:        resb 1
crash_env_loaded:   resb 1
crash_names:        resq 256            ; 128 pairs of (CUfunction, name)
crash_last:         resq 8              ; name, fn, gridxyz/blockx, blockyz/kind, layer/pos, token
crash_ring:         resq 256            ; 32 entries * 8 qwords

section .text

global cuda_check_or_die
global cuda_init_device
global cuda_load_ptx_module
global cuda_load_ptx_mod_raw
global cuda_get_function
global cuda_get_fn_raw
global cuda_load_ptx_kernel
global cuda_free_bytes
global cuda_alloc
global cuda_try_alloc
global cuda_free
global cuda_memset_zero
global cuda_memset_zero_async
global cuda_host_register
global cuda_host_unregister
global cuda_host_alloc
global cuda_htod
global cuda_dtoh
global cuda_htod_async
global cuda_dtoh_async
global cuda_launch
global cuda_launch_coop
global cuda_sync
global cuda_stream_create
global cuda_stream_sync
global cuda_graph_begin
global cuda_graph_end_instantiate
global cuda_graph_launch
global cuda_note_step
global cuda_note_layer

; ----------------------------------------------------------------------------
; void cuda_check_or_die(uint32 cu_result, const char *op_name)
; Exits with code 1 and prints structured error if cu_result != CUDA_SUCCESS.
; ----------------------------------------------------------------------------
cuda_check_or_die:
    test    edi, edi
    jz      .ok
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12, rsi

    mov     edi, 2
    lea     rsi, [rel err_prefix]
    call    write_cstr

    mov     edi, 2
    mov     rsi, r12
    call    write_cstr

    mov     edi, 2
    lea     rsi, [rel err_code_sep]
    call    write_cstr

    mov     edi, 2
    mov     esi, ebx
    call    write_u64

    mov     edi, 2
    lea     rsi, [rel err_nl]
    call    write_cstr

    mov     [rel crash_last_error], ebx
    call    crash_dump
    mov     edi, 1
    call    sys_exit_group
.ok:
    ret

; ----------------------------------------------------------------------------
; void cuda_init_device(CudaRuntime *rt, uint32 ordinal)
; Initializes CUDA driver, selects GPU ordinal, queries name, creates context.
; ----------------------------------------------------------------------------
cuda_init_device:
    push    rbx
    push    r12
    sub     rsp, 8              ; 16-byte align stack for PLT calls
    mov     rbx, rdi            ; rt
    mov     r12d, esi           ; ordinal
    call    crash_load_env

    ; cuInit(0)
    xor     edi, edi
    call    cuInit wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuInit]
    call    cuda_check_or_die

    ; cuDeviceGet(&rt->device, ordinal)
    lea     rdi, [rbx + CU_RT_DEVICE]
    mov     esi, r12d
    call    cuDeviceGet wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuDeviceGet]
    call    cuda_check_or_die

    ; cuDeviceGetName(rt->dev_name, 128, rt->device)
    lea     rdi, [rbx + CU_RT_DEV_NAME]
    mov     esi, 128
    mov     edx, [rbx + CU_RT_DEVICE]
    call    cuDeviceGetName wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuDeviceGetName]
    call    cuda_check_or_die

    ; cuCtxCreate_v2(&rt->ctx, 0, rt->device)
    lea     rdi, [rbx + CU_RT_CTX]
    xor     esi, esi
    mov     edx, [rbx + CU_RT_DEVICE]
    call    cuCtxCreate_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuCtxCreate]
    call    cuda_check_or_die

    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; CUmodule cuda_load_ptx_mod_raw(const char *ptx)
; ----------------------------------------------------------------------------
cuda_load_ptx_mod_raw:
    sub     rsp, 40             ; [rsp+0]=mod, [rsp+8..15]=opts, [rsp+16..31]=vals (16B aligned)
    mov     rsi, rdi            ; ptx
    mov     dword [rsp + 8], 5
    mov     dword [rsp + 12], 6
    lea     rax, [rel jit_err_buf]
    mov     byte [rax], 0
    mov     [rsp + 16], rax
    mov     qword [rsp + 24], 4096

    mov     rdi, rsp            ; &mod
    mov     edx, 2
    lea     rcx, [rsp + 8]
    lea     r8,  [rsp + 16]
    call    cuModuleLoadDataEx wrt ..plt
    test    eax, eax
    jz      .raw_ok
    push    rax
    mov     edi, 2
    lea     rsi, [rel err_jit_log]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel jit_err_buf]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel err_nl]
    call    write_cstr
    pop     rax
    mov     edi, eax
    lea     rsi, [rel op_cuModuleLoad]
    call    cuda_check_or_die
.raw_ok:
    mov     rax, [rsp]
    add     rsp, 40
    ret

; ----------------------------------------------------------------------------
; CUfunction cuda_get_fn_raw(CUmodule mod, const char *fn_name)
; ----------------------------------------------------------------------------
cuda_get_fn_raw:
    push    r12
    sub     rsp, 16
    mov     r12, rsi            ; fn_name
    mov     rsi, rdi            ; mod
    mov     rdx, r12            ; name
    mov     rdi, rsp            ; &fn
    call    cuModuleGetFunction wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuModuleGetFn]
    call    cuda_check_or_die
    mov     rax, [rsp]
    mov     rdi, rax
    mov     rsi, r12
    push    rax
    call    crash_register
    pop     rax
    add     rsp, 16
    pop     r12
    ret

; ----------------------------------------------------------------------------
; void cuda_memset_zero(CUdeviceptr dptr, uint64 bytes)
; ----------------------------------------------------------------------------
cuda_memset_zero:
    sub     rsp, 8
    mov     rdx, rsi            ; N bytes
    xor     esi, esi            ; uc = 0
    call    cuMemsetD8_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuMemsetD8]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void cuda_memset_zero_async(CUdeviceptr dptr, uint64 bytes, CUstream stream)
; ----------------------------------------------------------------------------
cuda_memset_zero_async:
    sub     rsp, 8
    mov     rcx, rdx            ; hStream
    mov     rdx, rsi            ; N bytes
    xor     esi, esi            ; uc = 0
    call    cuMemsetD8Async wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuMemsetD8A]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void *cuda_host_alloc(uint64 bytes)
; Portable pinned host memory. Returns 0 instead of exiting when the
; machine cannot lock that many pages.
; ----------------------------------------------------------------------------
cuda_host_alloc:
    sub     rsp, 24
    mov     rsi, rdi
    lea     rdi, [rsp]
    mov     edx, 1              ; CU_MEMHOSTALLOC_PORTABLE
    call    cuMemHostAlloc wrt ..plt
    test    eax, eax
    jnz     .fail
    mov     rax, [rsp]
    add     rsp, 24
    ret
.fail:
    xor     eax, eax
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; void cuda_host_register(void *ptr, uint64 bytes)
; Pins host memory so cuMemcpyHtoDAsync/DtoHAsync uses direct DMA without staging.
; ----------------------------------------------------------------------------
cuda_host_register:
    sub     rsp, 8
    xor     edx, edx            ; Flags = 0
    call    cuMemHostRegister_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuHostReg]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; void cuda_host_unregister(void *ptr)
; Releases a prior cuda_host_register so the mapping can be resized.
cuda_host_unregister:
    test    rdi, rdi
    jz      .done
    sub     rsp, 8
    call    cuMemHostUnregister wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuHostUnreg]
    call    cuda_check_or_die
    add     rsp, 8
.done:
    ret

; ----------------------------------------------------------------------------
; void cuda_load_ptx_module(CudaRuntime *rt, const char *ptx)
; Loads a null-terminated PTX string into rt->module with JIT error logging.
; ----------------------------------------------------------------------------
cuda_load_ptx_module:
    push    rbx
    sub     rsp, 32             ; [rsp+0..7]=opts[2], [rsp+8..23]=vals[2] (16B aligned)
    mov     rbx, rdi            ; rt

    ; CU_JIT_ERROR_LOG_BUFFER (5), CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES (6)
    mov     dword [rsp + 0], 5
    mov     dword [rsp + 4], 6
    lea     rax, [rel jit_err_buf]
    mov     byte [rax], 0
    mov     [rsp + 8], rax
    mov     qword [rsp + 16], 4096

    ; cuModuleLoadDataEx(&rt->module, ptx, 2, opts, vals)
    lea     rdi, [rbx + CU_RT_MODULE]
    ; rsi already holds ptx
    mov     edx, 2
    lea     rcx, [rsp + 0]
    lea     r8,  [rsp + 8]
    call    cuModuleLoadDataEx wrt ..plt
    test    eax, eax
    jz      .load_ok

    push    rax
    mov     edi, 2
    lea     rsi, [rel err_jit_log]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel jit_err_buf]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel err_nl]
    call    write_cstr
    pop     rax
    mov     edi, eax
    lea     rsi, [rel op_cuModuleLoad]
    call    cuda_check_or_die

.load_ok:
    add     rsp, 32
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; CUfunction cuda_get_function(CudaRuntime *rt, const char *fn_name)
; Resolves a kernel entry point from the loaded rt->module.
; ----------------------------------------------------------------------------
cuda_get_function:
    push    r12
    sub     rsp, 16             ; [rsp]=fn out
    mov     r12, rsi            ; fn_name
    mov     rsi, [rdi + CU_RT_MODULE]
    mov     rdx, r12            ; name
    mov     rdi, rsp            ; &fn
    call    cuModuleGetFunction wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuModuleGetFn]
    call    cuda_check_or_die
    mov     rax, [rsp]
    mov     rdi, rax
    mov     rsi, r12
    push    rax
    call    crash_register
    pop     rax
    add     rsp, 16
    pop     r12
    ret

; ----------------------------------------------------------------------------
; CUfunction cuda_load_ptx_kernel(CudaRuntime *rt, const char *ptx, const char *fn_name)
; Convenience wrapper: loads PTX module and resolves one function.
; ----------------------------------------------------------------------------
cuda_load_ptx_kernel:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rdx
    call    cuda_load_ptx_module
    mov     rdi, rbx
    mov     rsi, r12
    call    cuda_get_function
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 cuda_free_bytes(void)
; ----------------------------------------------------------------------------
cuda_free_bytes:
    sub     rsp, 24
    mov     rdi, rsp
    lea     rsi, [rsp + 8]
    call    cuMemGetInfo_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuMemGetInfo]
    call    cuda_check_or_die
    mov     rax, [rsp]
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; CUdeviceptr cuda_alloc(uint64 bytes)
; ----------------------------------------------------------------------------
cuda_alloc:
    sub     rsp, 24             ; [rsp] = CUdeviceptr out, 16B aligned
    mov     rsi, rdi            ; bytes
    mov     rdi, rsp            ; &dptr
    call    cuMemAlloc_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuMemAlloc]
    call    cuda_check_or_die
    mov     rax, [rsp]
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; CUdeviceptr cuda_try_alloc(uint64 bytes)
; Same driver call as cuda_alloc. Returns 0 when the request is rejected.
; ----------------------------------------------------------------------------
cuda_try_alloc:
    sub     rsp, 24
    mov     rsi, rdi
    mov     rdi, rsp
    call    cuMemAlloc_v2 wrt ..plt
    test    eax, eax
    mov     rax, [rsp]
    jz      .ok
    xor     eax, eax
.ok:
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; void cuda_free(CUdeviceptr dptr)
; ----------------------------------------------------------------------------
cuda_free:
    sub     rsp, 8
    call    cuMemFree_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuMemFree]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void cuda_htod(CUdeviceptr dst, const void *src, uint64 bytes)
; ----------------------------------------------------------------------------
cuda_htod:
    sub     rsp, 8
    call    cuMemcpyHtoD_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuMemcpyHtoD]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void cuda_dtoh(void *dst, CUdeviceptr src, uint64 bytes)
; ----------------------------------------------------------------------------
cuda_dtoh:
    sub     rsp, 8
    call    cuMemcpyDtoH_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuMemcpyDtoH]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void cuda_launch(CUfunction fn, const LaunchConfig *cfg)
; Launches a kernel on cfg->stream with structured LaunchConfig.
; ----------------------------------------------------------------------------
cuda_launch:
    push    rbx
    push    r12
    mov     r12, rdi            ; fn
    mov     rbx, rsi            ; cfg
    sub     rsp, 56             ; 5 stack args (40B) + 16B align

    ; Stack args 7..11
    mov     eax, [rbx + LAUNCH_BLOCK_Z]
    mov     [rsp + 0], rax
    mov     eax, [rbx + LAUNCH_SHARED_BYTES]
    mov     [rsp + 8], rax
    mov     rax, [rbx + LAUNCH_STREAM]
    mov     [rsp + 16], rax     ; hStream
    mov     rax, [rbx + LAUNCH_PARAMS_PTR]
    mov     [rsp + 24], rax     ; kernelParams
    mov     qword [rsp + 32], 0 ; extra = NULL

    ; Register args 1..6
    mov     rdi, r12
    mov     esi, [rbx + LAUNCH_GRID_X]
    mov     edx, [rbx + LAUNCH_GRID_Y]
    mov     ecx, [rbx + LAUNCH_GRID_Z]
    mov     r8d, [rbx + LAUNCH_BLOCK_X]
    mov     r9d, [rbx + LAUNCH_BLOCK_Y]
    call    cuLaunchKernel wrt ..plt

    mov     edi, eax
    lea     rsi, [rel op_cuLaunchKernel]
    call    cuda_check_or_die

    mov     rdi, r12
    mov     rsi, rbx
    xor     edx, edx
    call    crash_note_launch

    add     rsp, 56
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void cuda_launch_coop(CUfunction fn, const LaunchConfig *cfg)
; Cooperative grid launch via cuLaunchCooperativeKernel (supports grid sync).
; ----------------------------------------------------------------------------
cuda_launch_coop:
    push    rbx
    push    r12
    mov     r12, rdi            ; fn
    mov     rbx, rsi            ; cfg
    sub     rsp, 56             ; 4 stack args + 16B alignment

    mov     eax, [rbx + LAUNCH_BLOCK_Z]
    mov     [rsp + 0], rax
    mov     eax, [rbx + LAUNCH_SHARED_BYTES]
    mov     [rsp + 8], rax
    mov     rax, [rbx + LAUNCH_STREAM]
    mov     [rsp + 16], rax     ; hStream
    mov     rax, [rbx + LAUNCH_PARAMS_PTR]
    mov     [rsp + 24], rax     ; kernelParams

    mov     rdi, r12
    mov     esi, [rbx + LAUNCH_GRID_X]
    mov     edx, [rbx + LAUNCH_GRID_Y]
    mov     ecx, [rbx + LAUNCH_GRID_Z]
    mov     r8d, [rbx + LAUNCH_BLOCK_X]
    mov     r9d, [rbx + LAUNCH_BLOCK_Y]
    call    cuLaunchCooperativeKernel wrt ..plt

    mov     edi, eax
    lea     rsi, [rel op_cuLaunchCoop]
    call    cuda_check_or_die

    mov     rdi, r12
    mov     rsi, rbx
    mov     edx, 1
    call    crash_note_launch

    add     rsp, 56
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void cuda_sync(void)
; ----------------------------------------------------------------------------
cuda_sync:
    sub     rsp, 8
    call    cuCtxSynchronize wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuCtxSync]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; CUstream cuda_stream_create(void) — creates non-blocking stream (Flags = 1)
; ----------------------------------------------------------------------------
cuda_stream_create:
    sub     rsp, 24
    mov     rdi, rsp
    mov     esi, 1              ; CU_STREAM_NON_BLOCKING
    call    cuStreamCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuStreamCreate]
    call    cuda_check_or_die
    mov     rax, [rsp]
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; void cuda_stream_sync(CUstream stream)
; ----------------------------------------------------------------------------
cuda_stream_sync:
    sub     rsp, 8
    call    cuStreamSynchronize wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuStreamSync]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void cuda_htod_async(CUdeviceptr dst, const void *src, uint64 bytes, CUstream s)
; ----------------------------------------------------------------------------
cuda_htod_async:
    sub     rsp, 8
    call    cuMemcpyHtoDAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuMemcpyHtoDA]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void cuda_dtoh_async(void *dst, CUdeviceptr src, uint64 bytes, CUstream s)
; ----------------------------------------------------------------------------
cuda_dtoh_async:
    sub     rsp, 8
    call    cuMemcpyDtoHAsync_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuMemcpyDtoHA]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void cuda_graph_begin(CUstream stream)
; ----------------------------------------------------------------------------
cuda_graph_begin:
    sub     rsp, 8
    xor     esi, esi            ; CU_STREAM_CAPTURE_MODE_GLOBAL = 0
    call    cuStreamBeginCapture_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuBeginCap]
    call    cuda_check_or_die
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; CUgraphExec cuda_graph_end_instantiate(CUstream stream)
; Ends stream capture and instantiates an executable CUgraphExec.
; ----------------------------------------------------------------------------
cuda_graph_end_instantiate:
    sub     rsp, 24             ; [rsp+0]=CUgraph, [rsp+8]=CUgraphExec
    lea     rsi, [rsp + 0]
    call    cuStreamEndCapture wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuEndCap]
    call    cuda_check_or_die

    lea     rdi, [rsp + 8]      ; &graphExec
    mov     rsi, [rsp + 0]      ; hGraph
    xor     edx, edx            ; phErrorNode = NULL
    xor     ecx, ecx            ; logBuffer = NULL
    xor     r8d, r8d            ; bufferSize = 0
    call    cuGraphInstantiate_v2 wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuGraphInst]
    call    cuda_check_or_die

    mov     rax, [rsp + 8]
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; void cuda_graph_launch(CUgraphExec exec, CUstream stream)
; ----------------------------------------------------------------------------
cuda_graph_launch:
    sub     rsp, 8
    call    cuGraphLaunch wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_cuGraphLaunch]
    call    cuda_check_or_die
    xor     edi, edi
    xor     esi, esi
    mov     edx, 2
    call    crash_note_launch
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; Crash breadcrumbs. CUDA 719 is reported at the next synchronize, so the dump
; keeps the last kernel launch, decode position, and a short launch ring.
; ----------------------------------------------------------------------------
crash_load_env:
    cmp     byte [rel crash_env_loaded], 0
    jne     .done
    mov     byte [rel crash_env_loaded], 1
    sub     rsp, 8
    lea     rdi, [rel env_sync_each]
    call    getenv wrt ..plt
    test    rax, rax
    jz      .trace
    cmp     byte [rax], '1'
    jne     .trace
    mov     byte [rel crash_sync_each], 1
.trace:
    lea     rdi, [rel env_trace]
    call    getenv wrt ..plt
    test    rax, rax
    jz      .out
    cmp     byte [rax], '1'
    jne     .out
    mov     byte [rel crash_trace], 1
.out:
    add     rsp, 8
.done:
    ret

crash_register:
    ; rdi=CUfunction, rsi=name
    mov     eax, [rel crash_name_count]
    cmp     eax, 128
    jae     .done
    mov     ecx, eax
    shl     rcx, 4
    lea     rdx, [rel crash_names]
    mov     [rdx + rcx], rdi
    mov     [rdx + rcx + 8], rsi
    inc     dword [rel crash_name_count]
.done:
    ret

crash_lookup:
    ; rdi=CUfunction -> rax=name
    xor     ecx, ecx
.lp:
    cmp     ecx, [rel crash_name_count]
    jae     .miss
    mov     eax, ecx
    shl     rax, 4
    lea     rdx, [rel crash_names]
    cmp     [rdx + rax], rdi
    je      .hit
    inc     ecx
    jmp     .lp
.hit:
    mov     rax, [rdx + rax + 8]
    ret
.miss:
    lea     rax, [rel unknown_kernel]
    ret

cuda_note_step:
    ; edi=token_id, esi=pos
    mov     [rel crash_token], edi
    mov     [rel crash_pos], esi
    ret

cuda_note_layer:
    ; edi=layer
    mov     [rel crash_layer], edi
    ret

crash_note_launch:
    ; rdi=fn, rsi=cfg, edx=kind
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     ebx, edx
    cmp     ebx, 2
    je      .graph
    mov     rdi, r12
    call    crash_lookup
    jmp     .named
.graph:
    lea     rax, [rel op_cuGraph]
.named:
    lea     rdx, [rel crash_last]
    mov     [rdx], rax
    mov     [rdx + 8], r12
    test    r13, r13
    jz      .nogeom
    mov     ecx, [r13 + LAUNCH_GRID_X]
    mov     [rdx + 16], ecx
    mov     ecx, [r13 + LAUNCH_GRID_Y]
    mov     [rdx + 20], ecx
    mov     ecx, [r13 + LAUNCH_GRID_Z]
    mov     [rdx + 24], ecx
    mov     ecx, [r13 + LAUNCH_BLOCK_X]
    mov     [rdx + 28], ecx
    mov     ecx, [r13 + LAUNCH_BLOCK_Y]
    mov     [rdx + 32], ecx
    mov     ecx, [r13 + LAUNCH_BLOCK_Z]
    mov     [rdx + 36], ecx
    jmp     .store
.nogeom:
    xor     ecx, ecx
    mov     [rdx + 16], rcx
    mov     [rdx + 24], rcx
    mov     [rdx + 32], ecx
.store:
    mov     [rdx + 40], ebx
    mov     ecx, [rel crash_layer]
    mov     [rdx + 44], ecx
    mov     ecx, [rel crash_pos]
    mov     [rdx + 48], ecx
    mov     ecx, [rel crash_token]
    mov     [rdx + 52], ecx

    mov     eax, [rel crash_ring_idx]
    and     eax, 31
    mov     ecx, eax
    shl     rcx, 6
    lea     rdi, [rel crash_ring]
    add     rdi, rcx
    mov     rsi, rdx
    mov     ecx, 8
    rep     movsq
    inc     dword [rel crash_ring_idx]

    cmp     byte [rel crash_trace], 0
    je      .sync
    call    crash_print_last
.sync:
    cmp     byte [rel crash_sync_each], 0
    je      .done
    test    r13, r13
    jz      .done
    mov     rdi, [r13 + LAUNCH_STREAM]
    call    cuda_stream_sync
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

crash_print_last:
    push    rbx
    lea     rbx, [rel crash_last]
    mov     edi, 2
    lea     rsi, [rel trace_launch]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbx]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel err_grid]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 16]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_x]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 20]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_x]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 24]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_block]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 28]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_x]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 32]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_x]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 36]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_layer]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 44]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_pos]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 48]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_token]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 52]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_nl]
    call    write_cstr
    pop     rbx
    ret

crash_dump:
    push    rbx
    push    r12
    sub     rsp, 8

    mov     edi, [rel crash_last_error]
    lea     rsi, [rel crash_err_name]
    call    cuGetErrorName wrt ..plt
    test    eax, eax
    jnz     .no_name
    mov     edi, 2
    lea     rsi, [rel err_detail_hdr]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel crash_err_name]
    test    rsi, rsi
    jz      .no_name
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel err_nl]
    call    write_cstr
.no_name:
    mov     edi, [rel crash_last_error]
    lea     rsi, [rel crash_err_text]
    call    cuGetErrorString wrt ..plt
    test    eax, eax
    jnz     .crumbs
    mov     edi, 2
    lea     rsi, [rel err_detail_hdr]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel crash_err_text]
    test    rsi, rsi
    jz      .crumbs
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel err_nl]
    call    write_cstr
.crumbs:
    mov     edi, 2
    lea     rsi, [rel err_detail_hdr]
    call    write_cstr
    lea     rbx, [rel crash_last]
    mov     rsi, [rbx]
    test    rsi, rsi
    jnz     .have
    lea     rsi, [rel unknown_kernel]
.have:
    mov     edi, 2
    lea     rsi, [rel err_kernel]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbx]
    test    rsi, rsi
    jnz     .name
    lea     rsi, [rel unknown_kernel]
.name:
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel err_kind]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 40]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_grid]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 16]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_x]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 20]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_x]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 24]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_block]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 28]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_x]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 32]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_x]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 36]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_layer]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 44]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_pos]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 48]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_token]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 52]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_nl]
    call    write_cstr

    mov     edi, 2
    lea     rsi, [rel err_ring]
    call    write_cstr
    mov     eax, [rel crash_ring_idx]
    cmp     eax, 32
    jbe     .count
    mov     eax, 32
.count:
    mov     edi, 2
    mov     esi, eax
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_nl]
    call    write_cstr

    xor     r12d, r12d
.ring:
    mov     eax, [rel crash_ring_idx]
    cmp     eax, 32
    jbe     .limit
    mov     eax, 32
.limit:
    cmp     r12d, eax
    jae     .done
    mov     ecx, [rel crash_ring_idx]
    sub     ecx, eax
    add     ecx, r12d
    and     ecx, 31
    shl     rcx, 6
    lea     rbx, [rel crash_ring]
    add     rbx, rcx
    mov     edi, 2
    lea     rsi, [rel err_detail_hdr]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbx]
    test    rsi, rsi
    jnz     .rname
    lea     rsi, [rel unknown_kernel]
.rname:
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel err_layer]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 44]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_pos]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rbx + 48]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel err_nl]
    call    write_cstr
    inc     r12d
    jmp     .ring
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

