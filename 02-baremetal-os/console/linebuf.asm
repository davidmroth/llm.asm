; Bounded text cursor for one-line reports (xHCI note, power line).
; Pure: no I/O, so the host tests link it.
;
; Register contract, owned by the caller for the whole line:
;   rbx = cursor (next byte to write)
;   r13 = last writable byte; it always holds the terminating NUL
; A line that does not fit is cut at r13, never written past it.

bits 64
default rel

section .text

global line_putc
global line_put
global line_hex
global line_dec

; al = byte.
line_putc:
    cmp     rbx, r13
    jae     .drop
    mov     [rbx], al
    inc     rbx
    mov     byte [rbx], 0
.drop:
    ret

; rsi = cstring.
line_put:
    mov     al, [rsi]
    test    al, al
    jz      .done
    call    line_putc
    inc     rsi
    jmp     line_put
.done:
    ret

; rdi = value, esi = digit count. High nibble first, lower case.
line_hex:
    push    r12
    push    r14
    mov     r12, rdi
    mov     r14d, esi
.next:
    test    r14d, r14d
    jz      .done
    dec     r14d
    mov     rax, r12
    mov     ecx, r14d
    shl     ecx, 2
    shr     rax, cl
    and     eax, 15
    cmp     al, 10
    jb      .digit
    add     al, 'a' - 10
    jmp     .emit
.digit:
    add     al, '0'
.emit:
    call    line_putc
    jmp     .next
.done:
    pop     r14
    pop     r12
    ret

; edi = unsigned value. No leading zeros.
line_dec:
    push    r12
    sub     rsp, 16
    mov     eax, edi
    lea     r12, [rsp + 15]
    mov     byte [r12], 0
.next:
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     dl, '0'
    dec     r12
    mov     [r12], dl
    test    eax, eax
    jnz     .next
    mov     rsi, r12
    call    line_put
    add     rsp, 16
    pop     r12
    ret
