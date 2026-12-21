; expert_gem.asm — Q4_0 dot product and SiLU for one routed expert.
; No cache, stream, or layer state. Callers own the buffers.

bits 64
default rel

section .rodata
align 16
mask0f:     times 16 db 0x0f
align 16
word8:      dw 8
one:        dd 1.0
ln2:        dd 0.6931471824645996
inv_ln2:    dd 1.4426950408889634
tay1:       dd 1.0
tay2:       dd 0.5
tay3:       dd 0.1666666716337204
tay4:       dd 0.0416666679084301
tay5:       dd 0.008333333767950535
neg80:      dd -80.0
pos80:      dd 80.0
signbit:    dd 0x80000000
big:        dd 1.0e30

section .text
global q4_gemv
global q4_gemm_n
global expert_silu

; void q4_gemv(const uint8 *wq, const uint16 *ws, const float *x,
;              float *y, uint32 M, uint32 K)
; y[m] = sum_k ((nibble_k - 8) * fp16_scale) * x[k]
; K is a multiple of 32. wq rows are K/2 bytes; ws rows are K/16 bytes.
q4_gemv:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     ebx, r8d
    mov     r11d, r9d
    test    ebx, ebx
    jz      .none
    test    r11d, r11d
    jz      .none
.row:
    vxorps  ymm2, ymm2, ymm2
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, r11d
.block:
    movzx   eax, word [rsi]
    call    half_to_float
    vbroadcastss ymm1, xmm0
    vmovdqu xmm3, [rdi]
    vpand   xmm4, xmm3, [rel mask0f]
    vpsrlw  xmm3, xmm3, 4
    vpand   xmm3, xmm3, [rel mask0f]
    vpunpcklbw xmm5, xmm4, xmm3
    vpunpckhbw xmm6, xmm4, xmm3
    call    .acc16
    vmovaps xmm5, xmm6
    call    .acc16
    add     rdi, 16
    add     rsi, 2
    sub     ecx, 32
    jnz     .block
    vextractf128 xmm0, ymm2, 1
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss  [r15], xmm0
    mov     eax, r11d
    shr     eax, 1
    add     r12, rax
    shr     eax, 3
    add     r13, rax
    add     r15, 4
    dec     ebx
    jnz     .row
    vzeroupper
.none:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; xmm5 = 16 nibbles. ymm1 = scale. ymm2 = acc. rdx = x, advanced by 16 floats.
.acc16:
    vpmovsxbw ymm0, xmm5
    vpbroadcastw ymm3, [rel word8]
    vpsubw  ymm0, ymm0, ymm3
    vpmovsxwd ymm4, xmm0
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm4, ymm4, ymm1
    vmovups ymm3, [rdx]
    vmulps  ymm4, ymm4, ymm3
    vaddps  ymm2, ymm2, ymm4
    vextracti128 xmm0, ymm0, 1
    vpmovsxwd ymm4, xmm0
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm4, ymm4, ymm1
    vmovups ymm3, [rdx + 32]
    vmulps  ymm4, ymm4, ymm3
    vaddps  ymm2, ymm2, ymm4
    add     rdx, 64
    ret

; eax = fp16 bits -> xmm0 float. Preserves integer regs except eax/ecx/edx.
; Clobbers eax, r8, r10. Leaves rcx, rdx, and ymm2 alone.
half_to_float:
    mov     r10d, eax
    and     eax, 0x3ff
    mov     r8d, r10d
    shr     r8d, 10
    and     r8d, 0x1f
    and     r10d, 0x8000
    shl     r10d, 16
    cmp     r8d, 0
    je      .z
    cmp     r8d, 31
    je      .inf
    add     r8d, 112
    shl     r8d, 23
    shl     eax, 13
    or      eax, r8d
    or      eax, r10d
    movd    xmm0, eax
    ret
.z:
    movd    xmm0, r10d
    ret
.inf:
    mov     eax, 0x7f800000
    or      eax, r10d
    movd    xmm0, eax
    ret

; float expert_silu(float x) -> x / (1 + exp(-x))
expert_silu:
    sub     rsp, 8
    movss   [rsp], xmm0
    ; The scalar mask is not an aligned 16-byte XORPS operand.
    movss   xmm1, [rel signbit]
    xorps   xmm0, xmm1
    movss   xmm1, [rel neg80]
    maxss   xmm0, xmm1
    movss   xmm1, [rel pos80]
    minss   xmm0, xmm1
    movss   xmm1, [rel inv_ln2]
    mulss   xmm1, xmm0
    cvtss2si eax, xmm1
    cvtsi2ss xmm1, eax
    mulss   xmm1, [rel ln2]
    subss   xmm0, xmm1
    movss   xmm1, [rel tay5]
    mulss   xmm1, xmm0
    addss   xmm1, [rel tay4]
    mulss   xmm1, xmm0
    addss   xmm1, [rel tay3]
    mulss   xmm1, xmm0
    addss   xmm1, [rel tay2]
    mulss   xmm1, xmm0
    addss   xmm1, [rel tay1]
    mulss   xmm1, xmm0
    addss   xmm1, [rel one]
    add     eax, 127
    shl     eax, 23
    movd    xmm0, eax
    mulss   xmm0, xmm1
    addss   xmm0, [rel one]
    movss   xmm1, [rsp]
    divss   xmm1, xmm0
    movaps  xmm0, xmm1
    add     rsp, 8
    ret

; void q4_gemm_n(const uint8 *wq, const uint16 *ws, const float **x,
;                float **y, uint32 M, uint32 K, uint32 n)
; n is 1..8 in r10d. Each token shares one decode of the weight row.
; y pointers advance nowhere; row m is stored at y[t] + m.
q4_gemm_n:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 192
    mov     [rsp + 160], r8d
    mov     [rsp + 164], r9d
    mov     [rsp + 168], r10d
    mov     [rsp + 176], r8d
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    test    r8d, r8d
    jz      .none
    test    r9d, r9d
    jz      .none
    test    r10d, r10d
    jz      .none
.row:
    xor     eax, eax
.zero:
    cmp     eax, 8
    jge     .blocks
    mov     dword [rsp + 128 + rax * 4], 0
    inc     eax
    jmp     .zero
.blocks:
    mov     ebx, [rsp + 164]
    mov     rdi, r12
    mov     rsi, r13
.block:
    movzx   eax, word [rsi]
    call    half_to_float
    vbroadcastss ymm1, xmm0
    vmovdqu xmm3, [rdi]
    vpand   xmm4, xmm3, [rel mask0f]
    vpsrlw  xmm3, xmm3, 4
    vpand   xmm3, xmm3, [rel mask0f]
    vpunpcklbw xmm5, xmm4, xmm3
    vpunpckhbw xmm6, xmm4, xmm3
    lea     r10, [rsp]
    call    .store16
    vmovaps xmm5, xmm6
    lea     r10, [rsp + 64]
    call    .store16
    mov     eax, [rsp + 164]
    sub     eax, ebx
    mov     [rsp + 172], eax
    xor     ecx, ecx
.tok:
    cmp     ecx, [rsp + 168]
    jge     .next_block
    mov     [rsp + 180], rcx
    mov     rax, r14
    mov     rax, [rax + rcx * 8]
    mov     edx, [rsp + 172]
    shl     edx, 2
    add     rax, rdx
    lea     rdx, [rsp]
    vxorps  ymm2, ymm2, ymm2
    mov     r11d, 4
.dot:
    vmovups ymm4, [rdx]
    vmovups ymm3, [rax]
    vmulps  ymm4, ymm4, ymm3
    vaddps  ymm2, ymm2, ymm4
    add     rdx, 32
    add     rax, 32
    dec     r11d
    jnz     .dot
    vextractf128 xmm0, ymm2, 1
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    mov     ecx, [rsp + 180]
    movss   xmm1, [rsp + 128 + rcx * 4]
    addss   xmm0, xmm1
    movss   [rsp + 128 + rcx * 4], xmm0
    inc     ecx
    jmp     .tok
.next_block:
    add     rdi, 16
    add     rsi, 2
    sub     ebx, 32
    jnz     .block
    mov     eax, [rsp + 160]
    sub     eax, [rsp + 176]
    shl     eax, 2
    mov     [rsp + 184], eax
    xor     ecx, ecx
.store:
    cmp     ecx, [rsp + 168]
    jge     .advance
    mov     rax, r15
    mov     rax, [rax + rcx * 8]
    mov     edx, [rsp + 184]
    add     rax, rdx
    movss   xmm0, [rsp + 128 + rcx * 4]
    movss   [rax], xmm0
    inc     ecx
    jmp     .store
.advance:
    mov     eax, [rsp + 164]
    shr     eax, 1
    add     r12, rax
    shr     eax, 3
    add     r13, rax
    dec     dword [rsp + 176]
    jnz     .row
    vzeroupper
.none:
    add     rsp, 192
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; r10 = destination. xmm5 = 16 nibbles. ymm1 = scale. Advances r10 by 64.
.store16:
    vpmovsxbw ymm0, xmm5
    vpbroadcastw ymm3, [rel word8]
    vpsubw  ymm0, ymm0, ymm3
    vpmovsxwd ymm4, xmm0
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm4, ymm4, ymm1
    vmovups [r10], ymm4
    vextracti128 xmm0, ymm0, 1
    vpmovsxwd ymm4, xmm0
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm4, ymm4, ymm1
    vmovups [r10 + 32], ymm4
    add     r10, 64
    ret
