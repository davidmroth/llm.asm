; ============================================================================
; decode_pair.asm — Split one decode token's routed experts across both GPUs
;
; Even expert IDs stay on GPU 0. Odd expert IDs stay on GPU 1. Each card
; keeps its own cache of the experts it owns.
; ============================================================================

bits 64
default rel

%define PAIR_MAX_TOPK 32

section .bss
alignb 8
global pair_all_ids, pair_all_w
global pair_ids0, pair_w0, pair_n0
global pair_ids1, pair_w1, pair_n1
pair_all_ids:       resd PAIR_MAX_TOPK
pair_all_w:         resd PAIR_MAX_TOPK
pair_ids0:          resd PAIR_MAX_TOPK
pair_w0:            resd PAIR_MAX_TOPK
pair_ids1:          resd PAIR_MAX_TOPK
pair_w1:            resd PAIR_MAX_TOPK
pair_n0:            resd 1
pair_n1:            resd 1

section .text

; ----------------------------------------------------------------------------
; void decode_pair_split_routes(void)
; Reads pair_all_ids/pair_all_w and the count in edi.
; ----------------------------------------------------------------------------
global decode_pair_split_routes
decode_pair_split_routes:
    push    rbx
    push    r12
    xor     eax, eax
    mov     [rel pair_n0], eax
    mov     [rel pair_n1], eax
    xor     ebx, ebx
    lea     rsi, [rel pair_all_ids]
    lea     r8, [rel pair_all_w]
    lea     r9, [rel pair_ids0]
    lea     r10, [rel pair_w0]
    lea     r11, [rel pair_ids1]
.route:
    cmp     ebx, edi
    jge     .done
    mov     r12d, [rsi + rbx * 4]
    mov     ecx, [r8 + rbx * 4]
    test    r12d, 1
    jnz     .odd
    mov     eax, [rel pair_n0]
    mov     [r9 + rax * 4], r12d
    mov     [r10 + rax * 4], ecx
    inc     eax
    mov     [rel pair_n0], eax
    jmp     .next
.odd:
    mov     eax, [rel pair_n1]
    mov     [r11 + rax * 4], r12d
    lea     rdx, [rel pair_w1]
    mov     [rdx + rax * 4], ecx
    inc     eax
    mov     [rel pair_n1], eax
.next:
    inc     ebx
    jmp     .route
.done:
    pop     r12
    pop     rbx
    ret
