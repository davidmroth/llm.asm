; Calls the C function in rax with rdi and rsi, preserving every other
; caller-saved register and accepting any stack alignment. DT_HOOK in
; decode_timing.inc saves rax, rdi, rsi and flags around this.
bits 64
default rel

section .text
global decode_timing_guard
decode_timing_guard:
    push    rcx
    push    rdx
    push    r8
    push    r9
    push    r10
    push    r11
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    sub     rsp, 256
%assign i 0
%rep 16
    movdqa  [rsp + i * 16], xmm %+ i
%assign i i + 1
%endrep
    call    rax
%assign i 0
%rep 16
    movdqa  xmm %+ i, [rsp + i * 16]
%assign i i + 1
%endrep
    mov     rsp, rbp
    pop     rbp
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdx
    pop     rcx
    ret
