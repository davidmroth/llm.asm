; Half-open physical ranges. No hardware, so the host test can call it.

bits 64
default rel

section .text

; int32 ranges_overlap(a0, a1, b0, b1)
; rdi, rsi, rdx, rcx are the four endpoints. Empty ranges do not overlap.
global ranges_overlap
ranges_overlap:
    cmp     rdi, rsi
    jae     .no
    cmp     rdx, rcx
    jae     .no
    cmp     rdi, rcx
    jae     .no
    cmp     rdx, rsi
    jae     .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret
