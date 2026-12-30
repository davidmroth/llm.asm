; ============================================================================
; decode_pair.asm — Split one decode token's routed experts across both GPUs
;
; Even expert IDs stay on GPU 0. Odd expert IDs stay on GPU 1. Each card
; keeps its own cache of the experts it owns.
; ============================================================================

bits 64
default rel

%include "expert_dma.inc"

section .bss
alignb 8
global pair_ids0, pair_w0, pair_n0
global pair_ids1, pair_w1, pair_n1
global pair_owner_n, pair_helper_n
global pair_owner_ids, pair_owner_w
global pair_helper_ids, pair_helper_w
global pair_route_gpu0, pair_route_gpu1
pair_ids0:          resd PAIR_MAX_TOPK
pair_w0:            resd PAIR_MAX_TOPK
pair_ids1:          resd PAIR_MAX_TOPK
pair_w1:            resd PAIR_MAX_TOPK
pair_n0:            resd 1
pair_n1:            resd 1
pair_owner_n:       resd 1
pair_helper_n:      resd 1
alignb 8
pair_owner_ids:     resq 1
pair_owner_w:       resq 1
pair_helper_ids:    resq 1
pair_helper_w:      resq 1
pair_route_gpu0:    resq 1
pair_route_gpu1:    resq 1

section .text

; ----------------------------------------------------------------------------
; void decode_pair_split_routes(uint32_t count, const uint32_t *ids, const float *weights)
; Read the fenced router download directly; preserve order within each list.
; ----------------------------------------------------------------------------
global decode_pair_split_routes
decode_pair_split_routes:
    push    rbx
    push    r12
    xor     eax, eax
    mov     [rel pair_n0], eax
    mov     [rel pair_n1], eax
    xor     ebx, ebx
    mov     r8, rdx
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
    mov     eax, [rel pair_n0]
    add     [rel pair_route_gpu0], rax
    mov     eax, [rel pair_n1]
    add     [rel pair_route_gpu1], rax
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void decode_pair_bind_cards(uint32_t layer, uint32_t split_layer)
; The layer owner keeps its even or odd list. The other card is the helper.
; A one-sided route leaves one count at zero.
; ----------------------------------------------------------------------------
global decode_pair_bind_cards
decode_pair_bind_cards:
    cmp     edi, esi
    jb      .owner_gpu0
    mov     eax, [rel pair_n1]
    mov     [rel pair_owner_n], eax
    mov     eax, [rel pair_n0]
    mov     [rel pair_helper_n], eax
    lea     rax, [rel pair_ids1]
    mov     [rel pair_owner_ids], rax
    lea     rax, [rel pair_w1]
    mov     [rel pair_owner_w], rax
    lea     rax, [rel pair_ids0]
    mov     [rel pair_helper_ids], rax
    lea     rax, [rel pair_w0]
    mov     [rel pair_helper_w], rax
    ret
.owner_gpu0:
    mov     eax, [rel pair_n0]
    mov     [rel pair_owner_n], eax
    mov     eax, [rel pair_n1]
    mov     [rel pair_helper_n], eax
    lea     rax, [rel pair_ids0]
    mov     [rel pair_owner_ids], rax
    lea     rax, [rel pair_w0]
    mov     [rel pair_owner_w], rax
    lea     rax, [rel pair_ids1]
    mov     [rel pair_helper_ids], rax
    lea     rax, [rel pair_w1]
    mov     [rel pair_helper_w], rax
    ret

; ----------------------------------------------------------------------------
; void decode_pair_reset_routes(void)
; Clears the per-run even/odd route totals printed by the timing CLI.
; ----------------------------------------------------------------------------
global decode_pair_reset_routes
decode_pair_reset_routes:
    xor     eax, eax
    mov     [rel pair_route_gpu0], rax
    mov     [rel pair_route_gpu1], rax
    ret
