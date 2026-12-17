; ============================================================================
; ple.asm — Host FP16->FP32 Conversion, Multimodal Embedding Staging & PLE
;
; Single responsibility:
;   - Vectorized IEEE-754 FP16 -> FP32 expansion (matching scalar subnormal flush)
;   - Multimodal token & merged vision-patch embedding staging across HC streams
;   - 16-head prime-modulo n-gram Per-Layer Embedding (PLE) host mmap lookup
; ============================================================================

bits 64
default rel

%define ENGINE_PLE_OWNER 1
%include "engine_state.inc"

extern cuda_htod_async

section .rodata
align 16
half_sign:          times 4 dd 0x80000000
half_magnitude:     times 4 dd 0x0fffe000
half_bias:          times 4 dd 0x38000000
half_tiny:          times 4 dd 0x007fffff

section .text
global fp16_to_f32_scalar
global expand_half_row
global stage_embedding
global host_lookup_ple_into
global host_lookup_ple

; ----------------------------------------------------------------------------
; Helper: fp16_to_f32_scalar (edi = uint16 -> xmm0 = float32)
; Handles zero, normal, and subnormal/inf safely.
; ----------------------------------------------------------------------------
fp16_to_f32_scalar:
    mov     eax, edi
    and     eax, 0x7FFF
    jz      .z
    mov     ecx, edi
    and     ecx, 0x8000
    shl     ecx, 16
    mov     edx, eax
    shr     edx, 10
    test    edx, edx
    jz      .z                  ; flush tiny subnormals to 0
    add     edx, 112
    shl     edx, 23
    and     eax, 0x03FF
    shl     eax, 13
    or      eax, edx
    or      eax, ecx
    movd    xmm0, eax
    ret
.z:
    xorps   xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; r11 = source, r9 = destination, esi = count. Match the scalar conversion
; exactly, including its flush of both signs of zero and tiny values to +0.
; ----------------------------------------------------------------------------
expand_half_row:
    xor     r10d, r10d
    mov     eax, esi
    and     eax, -4
    jz      .tail
    pxor    xmm3, xmm3
.four:
    movq    xmm0, [r11 + r10*2]
    movdqa  xmm1, xmm3
    punpcklwd xmm1, xmm0
    movdqa  xmm0, xmm1
    pand    xmm1, [rel half_sign]
    psrld   xmm0, 3
    pand    xmm0, [rel half_magnitude]
    movdqa  xmm2, xmm0
    pcmpgtd xmm2, [rel half_tiny]
    paddd   xmm0, [rel half_bias]
    por     xmm0, xmm1
    pand    xmm0, xmm2
    movdqu  [r9 + r10*4], xmm0
    add     r10d, 4
    cmp     r10d, eax
    jb      .four
.tail:
    cmp     r10d, esi
    jae     .done
    movzx   edi, word [r11 + r10*2]
    call    fp16_to_f32_scalar
    movss   [r9 + r10*4], xmm0
    inc     r10d
    jmp     .tail
.done:
    ret

; ----------------------------------------------------------------------------
; edi = token ID, rsi = first stream of the output row, edx = absolute position.
; ----------------------------------------------------------------------------
stage_embedding:
    mov     r9, rsi
    mov     esi, [rel g_cfg_hidden]
    mov     ecx, [rel g_vision_count]
    test    ecx, ecx
    jz      .text
    lea     r8, [rel g_vision_grids]
    xor     r11d, r11d
.grid:
    mov     eax, edx
    sub     eax, [r8]
    jb      .text
    mov     r10d, [r8+4]
    imul    r10d, [r8+8]
    cmp     eax, r10d
    jb      .image
    add     r11d, r10d
    add     r8, 12
    dec     ecx
    jnz     .grid
.text:
    mov     r11d, edi
    imul    r11, rsi
    mov     rax, [rel g_embed_base]
    jmp     .expand
.image:
    add     r11d, eax
%if (MODEL_VISION_HIDDEN & (MODEL_VISION_HIDDEN - 1)) == 0
    shl     r11, __?ilog2e?__(MODEL_VISION_HIDDEN)
%else
    imul    r11, MODEL_VISION_HIDDEN
%endif
    lea     rax, [rel g_vision_rows]
.expand:
    lea     r11, [rax + r11*2]
    call    expand_half_row
    mov     ecx, [rel g_cfg_hc_d]
    sub     ecx, esi
    lea     rdi, [r9 + rsi*4]
    mov     rsi, r9
    ; Forward copy repeats the first stream over the remaining streams.
    rep movsd
    ret

; ----------------------------------------------------------------------------
; Host helper: host_lookup_ple_into(uint32 token_id, float *dst)
; Computes 16 prime-modulo n-gram hashes and decodes hidden FP16 -> FP32 into dst.
; ----------------------------------------------------------------------------
host_lookup_ple_into:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     [rsp + 16], rsi     ; dst float ptr
    mov     r12, [rel g_ple_base]
    test    r12, r12
    jz      .done

    mov     eax, edi            ; t0 = token_id
    mov     r13, [rel g_prev_tok1] ; t1
    mov     r14, [rel g_prev_tok2] ; t2
    ; Update history for next token
    mov     [rel g_prev_tok2], r13
    mov     [rel g_prev_tok1], rax

    ; mixed2 = (t0 * m0) ^ (t1 * m1)
    mov     rcx, rax
    imul    rcx, [r12 + PLEH_MULTIPLIERS + 0]
    mov     rdx, r13
    imul    rdx, [r12 + PLEH_MULTIPLIERS + 8]
    xor     rcx, rdx
    mov     [rsp + 0], rcx      ; mixed2

    ; mixed3 = mixed2 ^ (t2 * m2)
    mov     rdx, r14
    imul    rdx, [r12 + PLEH_MULTIPLIERS + 16]
    xor     rcx, rdx
    mov     [rsp + 8], rcx      ; mixed3

    mov     r15d, [r12 + PLEH_HEAD_DIM] ; head_dim (128 or 160)
    mov     ebp, [r12 + PLEH_NGRAM_HEADS] ; 16
    mov     ebx, [r12 + PLEH_HEADS_PER_NGRAM] ; 8
    xor     r8d, r8d            ; head_idx = 0

.head_lp:
    cmp     r8d, ebp
    jge     .done

    mov     rax, [rsp + 0]
    cmp     r8d, ebx
    cmovge  rax, [rsp + 8]
    ; unsigned remainder: row_in_head = rax % vocab_sizes[head_idx]
    xor     edx, edx
    div     qword [r12 + PLEH_VOCAB_SIZES + r8 * 8]
    add     rdx, [r12 + PLEH_OFFSETS + r8 * 8] ; global row index

    ; src = g_ple_table + row * head_dim * 2
    imul    rdx, r15
    shl     rdx, 1
    add     rdx, [rel g_ple_table]
    mov     r11, rdx

    ; dst = [rsp + 16] + head_idx * head_dim * 4
    mov     rax, r8
    imul    rax, r15
    mov     r9, [rsp + 16]
    lea     r9, [r9 + rax * 4]

    mov     esi, r15d
    call    expand_half_row
    inc     r8d
    jmp     .head_lp

.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Host helper: host_lookup_ple(uint32 token_id) -> uploads hidden*4 B FP32 to g_d_ple_emb
; ----------------------------------------------------------------------------
host_lookup_ple:
    cmp     qword [rel g_ple_base], 0
    je      .ret_empty
    sub     rsp, 8
    lea     rsi, [rel g_host_ple]
    call    host_lookup_ple_into
    mov     rdi, [rel g_d_ple_emb]
    lea     rsi, [rel g_host_ple]
    mov     edx, [rel g_cfg_hidden]
    shl     rdx, 2
    mov     rcx, [rel g_stream]
    call    cuda_htod_async
    add     rsp, 8
.ret_empty:
    ret
