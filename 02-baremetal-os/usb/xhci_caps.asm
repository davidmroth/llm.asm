; Pure xHCI capability / speed helpers and the one-line controller report.
; HCSPARAMS2 splits the scratchpad count into a high half at bits 25:21
; and a low half at bits 31:27. The high half is the more significant one.

bits 64
default rel

%include "xhci_caps.inc"

section .text

global xhci_scratch_count
global xhci_scratch_fits
global xhci_ep0_initial_mps
global xhci_format_note

extern line_putc
extern line_put
extern line_hex
extern line_dec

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

; edi = xHCI PORTSC speed ID (1=FS, 2=LS, 3=HS, >=4=SS/SS+).
; eax = spec-required initial EP0 Max Packet Size before GET_DESCRIPTOR.
xhci_ep0_initial_mps:
    cmp     edi, 4
    jae     .ss
    cmp     edi, 3
    je      .hs
    mov     eax, 8
    ret
.hs:
    mov     eax, 64
    ret
.ss:
    mov     eax, 512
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
    call    line_put
    mov     eax, [r12 + XhciNote.reason]
    cmp     eax, XHCI_NOTE_NONE
    je      .reason
    mov     edi, [r12 + XhciNote.bdf]
    call    note_bdf
    lea     rsi, [rel note_bar]
    call    line_put
    mov     rdi, [r12 + XhciNote.bar]
    mov     esi, 16
    call    line_hex
    lea     rsi, [rel note_sp]
    call    line_put
    mov     edi, [r12 + XhciNote.scratch]
    call    line_dec
    lea     rsi, [rel note_ports]
    call    line_put
    mov     edi, [r12 + XhciNote.ports]
    mov     esi, 8
    call    line_hex
    lea     rsi, [rel note_devs]
    call    line_put
    mov     edi, [r12 + XhciNote.devs]
    call    line_dec
    lea     rsi, [rel note_kbds]
    call    line_put
    mov     edi, [r12 + XhciNote.kbds]
    call    line_dec
    mov     al, ' '
    call    line_putc
.reason:
    call    note_reason
    mov     al, 10
    call    line_putc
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
    call    line_hex
    mov     al, ':'
    call    line_putc
    mov     eax, r12d
    shr     eax, 11
    and     eax, 31
    mov     edi, eax
    mov     esi, 2
    call    line_hex
    mov     al, '.'
    call    line_putc
    mov     eax, r12d
    shr     eax, 8
    and     eax, 7
    mov     edi, eax
    mov     esi, 1
    call    line_hex
    pop     r12
    ret

note_reason:
    mov     eax, [r12 + XhciNote.reason]
    cmp     eax, XHCI_NOTE_KEY
    ja      .bad
    lea     rdx, [rel reason_name]
    mov     rsi, [rdx + rax * 8]
    jmp     line_put
.bad:
    lea     rsi, [rel word_bad]
    jmp     line_put

section .rodata
align 8
note_pfx:   db "asm-llm: xhci ", 0
note_bar:   db " bar ", 0
note_sp:    db " sp ", 0
note_ports: db " ports ", 0
note_devs:  db " devs ", 0
note_kbds:  db " kbds ", 0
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
