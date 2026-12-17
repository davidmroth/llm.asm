; ============================================================================
; vision_positions.inc — 3D M-RoPE (T, H, W) logical position table builder
; edi = total cache slots for this request (including generation).
; Physical KV addresses stay sequential; only rotary angles use this table.
; ============================================================================
global engine_prepare_positions
global qwen4_prepare_positions
engine_prepare_positions:
qwen4_prepare_positions:
    push    rbx
    cmp     edi, [rel g_cfg_max_seq]
    ja      .invalid
    mov     rsi, [rel g_host_mrope]
    lea     r8, [rel g_vision_grids]
    mov     r9d, [rel g_vision_count]
    xor     ecx, ecx                ; physical slot
    xor     eax, eax                ; next logical position
.next:
    cmp     ecx, edi
    je      .upload
    test    r9d, r9d
    jz      .text
    cmp     ecx, [r8]
    je      .image
    ja      .invalid
.text:
    mov     [rsi], eax
    mov     [rsi + 4], eax
    mov     [rsi + 8], eax
    add     rsi, 12
    inc     ecx
    inc     eax
    jmp     .next
.image:
    mov     r10d, [r8 + 4]
    mov     r11d, [r8 + 8]
    test    r10d, r10d
    jz      .invalid
    test    r11d, r11d
    jz      .invalid
    add     r10d, eax               ; exclusive H endpoint
    add     r11d, eax               ; exclusive W endpoint
    mov     edx, eax
.row:
    mov     ebx, eax
.col:
    cmp     ecx, edi
    jae     .invalid
    mov     [rsi], eax
    mov     [rsi + 4], edx
    mov     [rsi + 8], ebx
    inc     ecx
    add     rsi, 12
    inc     ebx
    cmp     ebx, r11d
    jne     .col
    inc     edx
    cmp     edx, r10d
    jne     .row
    mov     eax, r10d
    cmp     eax, r11d
    cmovb   eax, r11d
    add     r8, 12
    dec     r9d
    jmp     .next
.upload:
    test    r9d, r9d
    jnz     .invalid
    imul    rdx, rcx, 12
    mov     rsi, [rel g_host_mrope]
    mov     rdi, [rel g_d_mrope]
    call    cuda_htod
    pop     rbx
    xor     eax, eax
    ret
.invalid:
    pop     rbx
    mov     eax, 1
    ret
