; ============================================================================
; engine_dispatch.inc — Kernel Launch Dispatcher & Primitive Operator Wrappers
; Included inside shared/cuda/engine.asm (.text section).
; ============================================================================

; ----------------------------------------------------------------------------
; Helper: init_kptrs(n_args in ecx) — fills g_kptrs[i] = &g_kargs[i]
; ----------------------------------------------------------------------------
init_kptrs:
    lea     rax, [rel g_kargs]
    lea     rdx, [rel g_kptrs]
    xor     r8d, r8d
.lp:
    cmp     r8d, ecx
    jge     .done
    lea     r9, [rax + r8 * 8]
    mov     [rdx + r8 * 8], r9
    inc     r8d
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; Helper: dispatch_kernel(rdi=fn, esi=gx, edx=gy, ecx=bx, r8d=by, r9d=nargs)
; ----------------------------------------------------------------------------
dispatch_kernel:
    mov     r10d, 1
dispatch_kernel_z:
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    push    r10
    sub     rsp, 8
    mov     ecx, r9d
    call    init_kptrs
    add     rsp, 8
    pop     r10
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi

    lea     rax, [rel g_lcfg]
    mov     [rax + LAUNCH_GRID_X], esi
    mov     [rax + LAUNCH_GRID_Y], edx
    mov     [rax + LAUNCH_GRID_Z], r10d
    mov     [rax + LAUNCH_BLOCK_X], ecx
    mov     [rax + LAUNCH_BLOCK_Y], r8d
    mov     dword [rax + LAUNCH_BLOCK_Z], 1
    mov     dword [rax + LAUNCH_SHARED_BYTES], 0
    lea     r10, [rel g_kptrs]
    mov     [rax + LAUNCH_PARAMS_PTR], r10
    mov     r10, [rel g_stream]
    mov     [rax + LAUNCH_STREAM], r10
    mov     rsi, rax
%ifdef GPU_MATH
    cmp     byte [rel gpu_math_active], 0
    jne     gpu_math_launch
    cmp     byte [rel prefill_math_active], 0
    jne     prefill_math_launch
%endif
    jmp     cuda_launch

; ----------------------------------------------------------------------------
; Helper: run_quant_q8(rdi=d_x, rsi=d_xq, rdx=d_xmeta, ecx=nb)
; ----------------------------------------------------------------------------
run_quant_q8:
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     rdi, [rel fn_quant_q8]
    mov     esi, ecx            ; gridX = nb
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 1
    mov     r9d, 3
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_gemv_q4(rdi=wq_off, rsi=ws_off, rdx=d_x, rcx=d_y, r8d=M, r9d=K)
; Quantizes d_x -> g_d_xq/g_d_xmeta, then falls through to run_gemv_q4_preq.
; ----------------------------------------------------------------------------
run_gemv_q4:
    push    rdi
    push    rsi
    push    rcx
    push    r8
    push    r9
    mov     rdi, rdx            ; d_x
    mov     rsi, [rel g_d_xq]
    mov     rdx, [rel g_d_xmeta]
    mov     ecx, r9d
    shr     ecx, 5              ; nb = K / 32
    call    run_quant_q8
    pop     r9
    pop     r8
    pop     rcx
    pop     rsi
    pop     rdi

; ----------------------------------------------------------------------------
; Helper: run_gemv_q4_preq(rdi=wq_off, rsi=ws_off, rcx=d_y, r8d=M, r9d=K)
; Reuses existing g_d_xq/g_d_xmeta without re-quantizing d_x.
; ----------------------------------------------------------------------------
run_gemv_q4_preq:
    mov     rax, [rel g_d_slab]
    lea     r10, [rax + rdi]    ; d_wq
    lea     r11, [rax + rsi]    ; d_ws

    mov     [rel g_kargs + 0], r10
    mov     [rel g_kargs + 8], r11
    mov     rax, [rel g_d_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], rcx
    mov     [rel g_kargs + 40], r8d
    mov     eax, r9d
    shr     eax, 5
    mov     [rel g_kargs + 48], eax

    mov     rdi, [rel fn_gemv_dp4a]
    lea     esi, [r8d + 3]
    shr     esi, 2
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 7
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_gemv_f32(rdi=w_off, rsi=d_x, rdx=d_y, ecx=M, r8d=K)
; ----------------------------------------------------------------------------
run_gemv_f32:
    mov     rax, [rel g_d_slab]
    add     rax, rdi
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     [rel g_kargs + 24], ecx
    mov     [rel g_kargs + 32], r8d

    mov     rdi, [rel fn_gemv_f32]
    lea     esi, [ecx + 3]
    shr     esi, 2
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 5
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_rmsnorm(rdi=d_x, rsi=w_off, rdx=d_out, ecx=n_groups, r8d=dim, r9d=w_shared)
; ----------------------------------------------------------------------------
run_rmsnorm:
    mov     rax, [rel g_d_slab]
    add     rax, rsi
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 16], rdx
    mov     [rel g_kargs + 24], r8d
    mov     [rel g_kargs + 32], r9d
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 40], eax

    mov     rdi, [rel fn_rmsnorm]
    mov     esi, ecx            ; gridX = n_groups
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 6
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_hc_mix(rdi=hc_norm_off, rsi=dn_q, rdx=dn_s, rcx=up_q, r8=up_s, r9=inj_off_or_0)
; Modular non-coop fused Hyper-Connection mixer (hc_down_silu + 4-stream hc_up_mix).
; ----------------------------------------------------------------------------
run_hc_mix:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rsi            ; dn_q
    mov     r13, rdx            ; dn_s
    mov     r14, rcx            ; up_q
    mov     r15, r8             ; up_s
    mov     rbx, r9             ; inj_off (0 for final mixer)
%ifdef GPU_MATH
    cmp     byte [rel gpu_math_active], 0
    je      .announced
    mov     eax, [rel g_cfg_hc_d]
    shl     rax, 32
    mov     esi, [rel g_cfg_hc]
    or      rsi, rax
    GM_ARGS gpu_math_expect_inject, {mov rdi, rbx}, {nop}
.announced:
%endif

    ; 1. g_d_hnorm = rmsnorm(g_d_h, hc_norm)
    mov     rsi, rdi
    mov     rdi, [rel g_d_h]
    mov     rdx, [rel g_d_hnorm]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm

    ; 2. Quantize g_d_hnorm -> g_d_xq / g_d_xmeta
    mov     rdi, [rel g_d_hnorm]
    mov     rsi, [rel g_d_xq]
    mov     rdx, [rel g_d_xmeta]
    mov     ecx, [rel g_cfg_hc_d]
    shr     ecx, 5
    call    run_quant_q8

    ; 3. Fused down_proj + silu(x / hc) -> g_d_hc_lr
    mov     rax, [rel g_d_slab]
    lea     rcx, [rax + r12]
    lea     rdx, [rax + r13]
    mov     [rel g_kargs + 0], rcx
    mov     [rel g_kargs + 8], rdx
    mov     rax, [rel g_d_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_hc_lr]
    mov     [rel g_kargs + 32], rax
    mov     eax, [rel g_cfg_hc_lr]
    mov     [rel g_kargs + 40], eax
    mov     ecx, [rel g_cfg_hc_d]
    shr     ecx, 5
    mov     [rel g_kargs + 48], ecx
    mov     ecx, [rel g_cfg_inv_hc]
    mov     [rel g_kargs + 56], ecx

    mov     rdi, [rel fn_hc_down_silu]
    lea     esi, [eax + 3]
    shr     esi, 2
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 8
    call    dispatch_kernel

    ; 4. Quantize g_d_hc_lr -> g_d_xq / g_d_xmeta
    mov     rdi, [rel g_d_hc_lr]
    mov     rsi, [rel g_d_xq]
    mov     rdx, [rel g_d_xmeta]
    mov     ecx, [rel g_cfg_hc_lr]
    shr     ecx, 5
    call    run_quant_q8

    ; 5. Fused 4-stream/warp up_proj + sigmoid + hc_mix_streams -> g_d_x
    mov     rax, [rel g_d_slab]
    lea     rcx, [rax + r14]
    lea     rdx, [rax + r15]
    mov     [rel g_kargs + 0], rcx
    mov     [rel g_kargs + 8], rdx
    mov     rax, [rel g_d_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_hnorm]
    mov     [rel g_kargs + 32], rax
    mov     rax, [rel g_d_x]
    mov     [rel g_kargs + 40], rax
    mov     eax, [rel g_cfg_hc]
    mov     [rel g_kargs + 48], eax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 56], eax
    mov     ecx, [rel g_cfg_hc_lr]
    shr     ecx, 5
    mov     [rel g_kargs + 64], ecx

    mov     rdi, [rel fn_hc_up_mix]
    lea     esi, [eax + 3]
    shr     esi, 2
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 9
    call    dispatch_kernel

    ; 6. If inj_off != 0: g_d_hc_inj = gemv_f32(inj_w, g_d_hnorm) [hc, hc_d]
    test    rbx, rbx
    jz      .done
    mov     rdi, rbx
    mov     rsi, [rel g_d_hnorm]
    mov     rdx, [rel g_d_hc_inj]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hc_d]
    call    run_gemv_f32

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Helper: run_hc_inject(void) — g_d_h += 2*sigmoid(g_d_hc_inj/hc) * g_d_y
; ----------------------------------------------------------------------------
run_hc_inject:
    mov     rax, [rel g_d_h]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_y]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_hc_inj]
    mov     [rel g_kargs + 16], rax
    mov     edx, [rel g_cfg_hc]
    mov     [rel g_kargs + 24], edx
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 32], eax

    mov     rdi, [rel fn_hc_inject]
    lea     esi, [eax + 255]
    shr     esi, 8
    ; edx already holds hc
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 5
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_vec_add(rdi=dst, rsi=src, edx=n)
; ----------------------------------------------------------------------------
run_vec_add:
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], edx
    mov     rdi, [rel fn_vec_add]
    lea     esi, [edx + 255]
    shr     esi, 8
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 3
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_quant_q8_wave(rdi=d_x, rsi=d_xq, rdx=d_xmeta, rcx=tasks,
;          r8d=full_rows, r9d=nb, r10d=tile_count)
; Quantize only the rows named by the wave task table. full_rows is the
; pitch basis (round up to 32), not the number of rows this wave owns.
; ----------------------------------------------------------------------------
run_quant_q8_wave:
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     [rel g_kargs + 24], rcx
    mov     [rel g_kargs + 32], r8d
    mov     [rel g_kargs + 40], r9d
    lea     esi, [r9 + 3]
    shr     esi, 2
    mov     edx, r10d
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 6
    mov     rdi, [rel fn_quant_q8_wave]
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_quant_q8_bm(rdi=d_x, rsi=d_xq, rdx=d_xmeta, ecx=B_rows, r8d=nb)
; Convert row-major input to block-major Q8_0 for batched prefill.
; ----------------------------------------------------------------------------
run_quant_q8_bm:
    xor     eax, eax
run_quant_q8_mix:
    mov     [rel g_kargs + 40], eax
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     [rel g_kargs + 24], ecx
    mov     [rel g_kargs + 32], r8d
    lea     esi, [r8 + 3]
    shr     esi, 2
    push    rsi
    push    rcx
    sub     rsp, 16
    mov     edi, [rsp + 16]
    lea     rsi, [rsp]
    lea     rdx, [rsp + 4]
    extern  prefill_quant_grid
    call    prefill_quant_grid
    mov     edx, [rsp]
    mov     r10d, [rsp + 4]
    add     rsp, 16
    pop     rcx
    pop     rsi
    mov     rdi, [rel fn_quant_q8_bm]
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 6
    jmp     dispatch_kernel_z

; ----------------------------------------------------------------------------
; Helper: run_gemm_q4_tc(rdi=wq_off, rsi=ws_off, rdx=d_x, rcx=d_y, r8d=M, r9d=K)
; Quantizes d_x [B, K] -> g_d_pf_xq/xmeta, then runs Tensor Core Q4xQ8 GEMM.
; Uses g_pf_B as batch size B.
; ----------------------------------------------------------------------------
run_gemm_q4_tc:
    cmp     byte [rel g_verify_serial_dense], 0
    jne     run_gemm_q4_serial_rows
    push    rdi
    push    rsi
    push    rcx
    push    r8
    push    r9
    mov     rdi, rdx
    mov     rsi, [rel g_d_pf_xq]
    mov     rdx, [rel g_d_pf_xmeta]
    mov     ecx, [rel g_pf_B]
    mov     r8d, r9d
    shr     r8d, 5              ; nb = K / 32
    call    run_quant_q8_bm
    pop     r9
    pop     r8
    pop     rcx
    pop     rsi
    pop     rdi

; ----------------------------------------------------------------------------
; Helper: run_gemm_q4_tc_preq(rdi=wq_off, rsi=ws_off, rcx=d_y, r8d=M, r9d=K)
; Reuses existing g_d_pf_xq/g_d_pf_xmeta for Tensor Core Q4xQ8 GEMM.
; ----------------------------------------------------------------------------
run_gemm_q4_tc_preq:
    cmp     byte [rel g_verify_serial_dense], 0
    jne     run_gemm_q4_serial_preq
    mov     rax, [rel g_d_slab]
    lea     r10, [rax + rdi]
    lea     r11, [rax + rsi]
    mov     [rel g_kargs + 0], r10
    mov     [rel g_kargs + 8], r11
    mov     rax, [rel g_d_pf_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     [rel g_kargs + 32], rcx
    mov     [rel g_kargs + 40], r8d
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 48], edx
    mov     eax, r9d
    shr     eax, 5
    mov     [rel g_kargs + 56], eax

    mov     rdi, [rel fn_gemm_q4_tc]
    lea     esi, [r8d + 63]
    shr     esi, 6              ; (M + 63) / 64
    cmp     r8d, 256
    jne     .wide
    cmp     r9d, 8192
    jne     .wide
    test    edx, 7
    jnz     .wide
    mov     rdi, [rel fn_gemm_q4_narrow]
    shr     edx, 3
    jmp     .launch
.wide:
    add     edx, 31
    shr     edx, 5              ; (B + 31) / 32
.launch:
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 8
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_gemm_f32_b(rdi=w_off, rsi=d_x, rdx=d_y, ecx=M, r8d=K)
; ----------------------------------------------------------------------------
run_gemm_f32_b:
    cmp     byte [rel g_verify_serial_dense], 0
    jne     run_gemm_f32_serial_rows
    xor     r10d, r10d
    xor     r11d, r11d
run_gemm_f32_pair_b:
    mov     [rel g_kargs + 48], r10
    mov     [rel g_kargs + 56], r11
    mov     rax, [rel g_d_slab]
    add     rax, rdi
    mov     [rel g_kargs + 0], rax
    mov     [rel g_kargs + 8], rsi
    mov     [rel g_kargs + 16], rdx
    mov     [rel g_kargs + 24], ecx
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 32], edx
    mov     [rel g_kargs + 40], r8d

    mov     rdi, [rel fn_gemm_f32_b]
    lea     esi, [ecx + 3]
    shr     esi, 2
    test    r10, r10
    jz      .ordinary
    shr     edx, 2
    jmp     .launch
.ordinary:
    ; Narrow projections need more independent blocks to fill the GPU.
    cmp     ecx, 4
    jbe     .launch
    add     edx, 7
    shr     edx, 3              ; gridY = (B + 7) / 8
.launch:
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 8
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_rmsnorm_b(rdi=d_x, rsi=w_off, rdx=d_out, ecx=ngrp, r8d=dim, r9d=w_shared)
; ----------------------------------------------------------------------------
run_rmsnorm_b:
    xor     r10d, r10d
    xor     r11d, r11d
    jmp     run_rmsnorm_outputs
run_rmsnorm_mix:
    test    r8d, 31
    jnz     run_rmsnorm_b
    mov     r10, [rel g_d_pf_xq]
    mov     r11, [rel g_d_pf_xmeta]
run_rmsnorm_outputs:
    mov     [rel g_kargs + 64], r10
    mov     [rel g_kargs + 72], r11
    mov     rax, [rel g_d_slab]
    add     rax, rsi
    mov     [rel g_kargs + 0], rdi
    mov     [rel g_kargs + 8], rax
    mov     [rel g_kargs + 16], rdx
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 24], edx
    mov     [rel g_kargs + 32], ecx
    mov     [rel g_kargs + 40], r8d
    mov     [rel g_kargs + 48], r9d
    mov     eax, [rel g_cfg_rms_eps]
    mov     [rel g_kargs + 56], eax

    mov     rdi, [rel fn_rmsnorm_b]
    mov     esi, ecx            ; gridX = ngrp
    ; edx already holds B
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 10
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Helper: run_hc_mix_b(rdi=hc_norm_off, rsi=dn_q, rdx=dn_s, rcx=up_q, r8=up_s, r9=inj_off_or_0)
; Batched Hyper-Connection mixer over g_d_pf_h -> g_d_pf_x (+ g_d_pf_hc_inj).
; ----------------------------------------------------------------------------
run_hc_mix_b:
    cmp     byte [rel g_verify_serial_dense], 0
    jne     hc_mix_serial_rows
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15, r8
    mov     rbx, r9

    ; 1. g_d_pf_hnorm = rmsnorm(g_d_pf_h, hc_norm)
    mov     rsi, rdi
    mov     rdi, [rel g_d_pf_h]
    mov     rdx, [rel g_d_pf_hnorm]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hidden]
    xor     r9d, r9d
    call    run_rmsnorm_mix

    mark mix_normalize
    ; 2. g_d_pf_hc_lr = down_proj(g_d_pf_hnorm) [B, hc_lr]
    mov     rdi, r12
    mov     rsi, r13
    mov     rcx, [rel g_d_pf_hc_lr]
    mov     r8d, [rel g_cfg_hc_lr]
    mov     r9d, [rel g_cfg_hc_d]
    test    dword [rel g_cfg_hidden], 31
    jnz     .separate_quant
    call    run_gemm_q4_tc_preq
    jmp     .down_ready
.separate_quant:
    mov     rdx, [rel g_d_pf_hnorm]
    call    run_gemm_q4_tc
.down_ready:

    mark mix_down
    ; 3. Apply SiLU while converting the low-rank output, without a round trip.
    mov     rdi, [rel g_d_pf_hc_lr]
    mov     rsi, [rel g_d_pf_xq]
    mov     rdx, [rel g_d_pf_xmeta]
    mov     ecx, [rel g_pf_B]
    mov     r8d, [rel g_cfg_hc_lr]
    shr     r8d, 5
    mov     eax, [rel g_cfg_inv_hc]
    call    run_quant_q8_mix

    ; Keep all four streams on chip for full tiles of the native 2048/256 model.
    cmp     dword [rel g_cfg_hc_lr], 256
    jne     .split_mix
    cmp     dword [rel g_cfg_hidden], 2048
    jne     .split_mix
    cmp     dword [rel g_cfg_hc], 4
    jne     .split_mix
    mov     edx, [rel g_pf_B]
    test    edx, 31
    jnz     .split_mix
    mov     rax, [rel g_d_slab]
    lea     rcx, [rax + r14]
    mov     [rel g_kargs], rcx
    add     rax, r15
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_xq]
    mov     [rel g_kargs + 16], rax
    mov     rax, [rel g_d_pf_xmeta]
    mov     [rel g_kargs + 24], rax
    mov     rax, [rel g_d_pf_x]
    mov     [rel g_kargs + 32], rax
    mov     [rel g_kargs + 40], edx
    mov     rax, [rel g_d_pf_hnorm]
    mov     [rel g_kargs + 48], rax
    mov     rdi, [rel fn_hc_up_mix_b]
    mov     esi, 128
    shr     edx, 5
    mov     ecx, 32
    mov     r8d, 4
    mov     r9d, 7
    call    dispatch_kernel
    jmp     .mixed
.split_mix:
    ; 4. g_d_pf_hc_up = up_proj(g_d_pf_hc_lr) [B, hc_d]
    mov     rdi, r14
    mov     rsi, r15
    mov     rcx, [rel g_d_pf_hc_up]
    mov     r8d, [rel g_cfg_hc_d]
    mov     r9d, [rel g_cfg_hc_lr]
    call    run_gemm_q4_tc_preq

    mark mix_up_and_scale
    ; 5. hc_mix_streams_batched(hnorm, hc_up, x, B, hc, hidden)
    mov     rax, [rel g_d_pf_hnorm]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_hc_up]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_x]
    mov     [rel g_kargs + 16], rax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 24], edx
    mov     eax, [rel g_cfg_hc]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 40], eax
    mov     rdi, [rel fn_hc_mix_b]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 6
    call    dispatch_kernel

.mixed:
    mark mix_streams
    ; 6. If inj_off != 0: g_d_pf_hc_inj = gemm_f32_batched(inj_w, hnorm)
    test    rbx, rbx
    jz      .done
    mov     rdi, rbx
    mov     rsi, [rel g_d_pf_hnorm]
    mov     rdx, [rel g_d_pf_hc_inj]
    mov     ecx, [rel g_cfg_hc]
    mov     r8d, [rel g_cfg_hc_d]
    call    run_gemm_f32_b

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Helper: run_hc_inject_b(void)
; ----------------------------------------------------------------------------
run_hc_inject_b:
    xor     eax, eax
run_hc_inject_shared_b:
    mov     [rel g_kargs + 48], rax
    mov     rax, [rel g_d_pf_sh_glogit]
    mov     [rel g_kargs + 56], rax
    mov     rax, [rel g_d_pf_h]
    mov     [rel g_kargs + 0], rax
    mov     rax, [rel g_d_pf_y]
    mov     [rel g_kargs + 8], rax
    mov     rax, [rel g_d_pf_hc_inj]
    mov     [rel g_kargs + 16], rax
    mov     edx, [rel g_pf_B]
    mov     [rel g_kargs + 24], edx
    mov     eax, [rel g_cfg_hc]
    mov     [rel g_kargs + 32], eax
    mov     eax, [rel g_cfg_hidden]
    mov     [rel g_kargs + 40], eax
    mov     rdi, [rel fn_hc_inj_b]
    lea     esi, [eax + 255]
    shr     esi, 8
    mov     ecx, 256
    mov     r8d, 1
    mov     r9d, 8
    jmp     dispatch_kernel

; ----------------------------------------------------------------------------
; Grouped verify keeps serial Q4 dense math. Tensor Core reductions drift from
; dp4a decode even when the residual rows match on entry.
; ----------------------------------------------------------------------------
extern g_verify_serial_dense
extern g_verify_dense_x

; rdi=wq, rsi=ws, rdx=x, rcx=y, r8d=M, r9d=K
run_gemm_q4_serial_rows:
    mov     [rel g_verify_dense_x], rdx
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     ebp, r8d
    mov     ebx, r9d
    xor     ecx, ecx
.row:
    cmp     ecx, [rel g_pf_B]
    jae     .done
    mov     [rsp], rcx
    mov     eax, ecx
    imul    eax, ebx
    lea     rdx, [r14 + rax * 4]
    mov     eax, [rsp]
    imul    eax, ebp
    lea     rcx, [r15 + rax * 4]
    mov     rdi, r12
    mov     rsi, r13
    mov     r8d, ebp
    mov     r9d, ebx
    call    run_gemv_q4
    mov     rcx, [rsp]
    inc     ecx
    jmp     .row
.done:
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

run_gemm_q4_serial_preq:
    mov     rdx, [rel g_verify_dense_x]
    jmp     run_gemm_q4_serial_rows

; rdi=w, rsi=x, rdx=y, ecx=M, r8d=K
run_gemm_f32_serial_rows:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     ebp, ecx
    mov     ebx, r8d
    xor     r15d, r15d
.row:
    cmp     r15d, [rel g_pf_B]
    jae     .done
    mov     eax, r15d
    imul    eax, ebx
    lea     rsi, [r13 + rax * 4]
    mov     eax, r15d
    imul    eax, ebp
    lea     rdx, [r14 + rax * 4]
    mov     rdi, r12
    mov     ecx, ebp
    mov     r8d, ebx
    call    run_gemv_f32
    inc     r15d
    jmp     .row
.done:
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

hc_mix_serial_rows:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 40
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     rbx, r8
    mov     rbp, r9
    mov     rax, [rel g_d_h]
    mov     [rsp + 8], rax
    mov     rax, [rel g_d_x]
    mov     [rsp + 16], rax
    mov     rax, [rel g_d_hc_inj]
    mov     [rsp + 24], rax
    xor     ecx, ecx
.row:
    cmp     ecx, [rel g_pf_B]
    jae     .done
    mov     [rsp], ecx
    mov     eax, ecx
    imul    eax, [rel g_cfg_hc_d]
    mov     rdx, [rel g_d_pf_h]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_h], rdx
    mov     eax, ecx
    imul    eax, [rel g_cfg_hidden]
    mov     rdx, [rel g_d_pf_x]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_x], rdx
    mov     eax, ecx
    imul    eax, [rel g_cfg_hc]
    mov     rdx, [rel g_d_pf_hc_inj]
    lea     rdx, [rdx + rax * 4]
    mov     [rel g_d_hc_inj], rdx
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, r15
    mov     r8, rbx
    mov     r9, rbp
    call    run_hc_mix
    mov     ecx, [rsp]
    inc     ecx
    jmp     .row
.done:
    mov     rax, [rsp + 8]
    mov     [rel g_d_h], rax
    mov     rax, [rsp + 16]
    mov     [rel g_d_x], rax
    mov     rax, [rsp + 24]
    mov     [rel g_d_hc_inj], rax
    add     rsp, 40
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
