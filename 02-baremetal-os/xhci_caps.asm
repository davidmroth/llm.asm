; Pure xHCI capability decode and the one-line controller report.
; HCSPARAMS2 splits the scratchpad count into a high half at bits 25:21
; and a low half at bits 31:27. The high half is the more significant one.

bits 64
default rel

%include "xhci_caps.inc"

section .text

global xhci_scratch_count
global xhci_scratch_fits
global xhci_format_note

; edi = HCSPARAMS2. eax = scratchpad pages, 0..1023.
xhci_scratch_count:
    mov     eax, edi
    shr     eax, 21
    and     eax, 31
    shl     eax, 5
    mov     ecx, edi
    shr     ecx, 27
    and     ecx, 31
    or      eax, ecx
    ret

; edi = page count. eax = 1 when the DMA window can publish that many.
xhci_scratch_fits:
    cmp     edi, XHCI_SCRATCH_MAX
    ja      .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; rdi = XhciNote*, rsi = dest, rdx = exclusive end.
; eax = bytes written, not counting the NUL. A short buffer is truncated.
xhci_format_note:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r14, rsi
    mov     r13, rdx
    dec     r13
    cmp     r14, r13
    ja      .empty
    mov     rbx, r14
    mov     byte [rbx], 0
    lea     rsi, [rel note_pfx]
    call    note_put
    mov     eax, [r12 + XhciNote.reason]
    cmp     eax, XHCI_NOTE_NONE
    je      .reason
    mov     edi, [r12 + XhciNote.bdf]
    call    note_bdf
    lea     rsi, [rel note_bar]
    call    note_put
    mov     rdi, [r12 + XhciNote.bar]
    mov     esi, 16
    call    note_hex
    lea     rsi, [rel note_sp]
    call    note_put
    mov     edi, [r12 + XhciNote.scratch]
    call    note_dec
    lea     rsi, [rel note_ports]
    call    note_put
    mov     edi, [r12 + XhciNote.ports]
    mov     esi, 8
    call    note_hex
    mov     al, ' '
    call    note_putc
.reason:
    call    note_reason
    mov     al, 10
    call    note_putc
    mov     rax, rbx
    sub     rax, r14
    jmp     .out
.empty:
    xor     eax, eax
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; edi = packed bdf. rbx = cursor, r13 = last index.
note_bdf:
    push    r12
    mov     r12d, edi
    mov     eax, r12d
    shr     eax, 16
    mov     edi, eax
    mov     esi, 2
    call    note_hex
    mov     al, ':'
    call    note_putc
    mov     eax, r12d
    shr     eax, 11
    and     eax, 31
    mov     edi, eax
    mov     esi, 2
    call    note_hex
    mov     al, '.'
    call    note_putc
    mov     eax, r12d
    shr     eax, 8
    and     eax, 7
    mov     edi, eax
    mov     esi, 1
    call    note_hex
    pop     r12
    ret

note_reason:
    mov     eax, [r12 + XhciNote.reason]
    cmp     eax, XHCI_NOTE_KEY
    ja      .bad
    lea     rdx, [rel reason_name]
    mov     rsi, [rdx + rax * 8]
    jmp     note_put
.bad:
    lea     rsi, [rel word_bad]
    jmp     note_put

; rsi = cstring.
note_put:
    mov     al, [rsi]
    test    al, al
    jz      .done
    call    note_putc
    inc     rsi
    jmp     note_put
.done:
    ret

; al = byte.
note_putc:
    cmp     rbx, r13
    jae     .drop
    mov     [rbx], al
    inc     rbx
    mov     byte [rbx], 0
.drop:
    ret

; rdi = value, esi = digit count. High nibble first.
note_hex:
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
    call    note_putc
    jmp     .next
.done:
    pop     r14
    pop     r12
    ret

; edi = unsigned value. No leading zeros.
note_dec:
    push    r12
    mov     eax, edi
    lea     r12, [rel dec_tmp + 15]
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
    call    note_put
    pop     r12
    ret

section .rodata
align 8
note_pfx:   db "asm-llm: xhci ", 0
note_bar:   db " bar ", 0
note_sp:    db " sp ", 0
note_ports: db " ports ", 0
word_none:  db "none", 0
word_nobar: db "nobar", 0
word_nomap: db "nomap", 0
word_nocap: db "nocap", 0
word_over:  db "over", 0
word_reset: db "reset", 0
word_dma:   db "dma", 0
word_run:   db "run", 0
word_empty: db "empty", 0
word_key:   db "key", 0
word_bad:   db "bad", 0

align 8
reason_name:
    dq word_none
    dq word_nobar
    dq word_nomap
    dq word_nocap
    dq word_over
    dq word_reset
    dq word_dma
    dq word_run
    dq word_empty
    dq word_key

section .bss
dec_tmp: resb 16
