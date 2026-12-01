; One poll loop for every attached input device.
; Adding a keyboard means one more pointer in input_table.

bits 64
default rel

%include "input.inc"

section .text

global input_bus_init
global input_poll
global input_kbd_name
global input_notes

extern serial_is_present
extern serial_try_getc
extern ps2_device
extern xhci_device

%define INPUT_DEV_COUNT 3

; void input_bus_init(void)
input_bus_init:
    push    rbx
    push    r12
    mov     dword [rel poll_cursor], 0
    lea     rbx, [rel input_table]
.probe:
    mov     r12, [rbx]
    test    r12, r12
    jz      .name
    mov     rdi, r12
    mov     rax, [r12 + InputDevice.ops]
    call    [rax + InputOps.probe]
    mov     [r12 + InputDevice.alive], al
    add     rbx, 8
    jmp     .probe
.name:
    call    input_compose_name
    call    input_gather_notes
    pop     r12
    pop     rbx
    ret

; int32 input_poll(void) -> byte, or -1
; Round-robin across input_table so no noisy device can ever starve another.
input_poll:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel input_table]
    mov     r13d, INPUT_DEV_COUNT
.next:
    test    r13d, r13d
    jz      .none
    dec     r13d
    mov     eax, [rel poll_cursor]
    lea     ecx, [rax + 1]
    cmp     ecx, INPUT_DEV_COUNT
    jb      .store_cur
    xor     ecx, ecx
.store_cur:
    mov     [rel poll_cursor], ecx
    mov     r12, [rbx + rax * 8]
    cmp     byte [r12 + InputDevice.alive], 0
    je      .next
    mov     rdi, r12
    mov     rax, [r12 + InputDevice.ops]
    call    [rax + InputOps.poll]
    cmp     eax, -1
    jne     .out
    jmp     .next
.none:
    mov     eax, -1
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Keyboard drivers that attached, joined by '+'. "none" when no keyboard did.
input_compose_name:
    push    rbx
    push    r12
    push    r13
    lea     r12, [rel input_kbd_name]
    mov     r13, r12
    add     r13, 31
    mov     byte [r12], 0
    xor     ebx, ebx
    lea     r8, [rel input_table]
.walk:
    mov     r9, [r8]
    test    r9, r9
    jz      .finish
    cmp     byte [r9 + InputDevice.alive], 0
    je      .advance
    test    byte [r9 + InputDevice.flags], INPUT_F_KEYBOARD
    jz      .advance
    test    ebx, ebx
    jz      .copy
    cmp     r12, r13
    jae     .finish
    mov     byte [r12], '+'
    inc     r12
.copy:
    mov     rsi, [r9 + InputDevice.name]
    mov     rdi, r12
    mov     rdx, r13
    call    input_append
    mov     r12, rdi
    inc     ebx
.advance:
    add     r8, 8
    jmp     .walk
.finish:
    test    ebx, ebx
    jnz     .out
    lea     rsi, [rel name_none]
    lea     rdi, [rel input_kbd_name]
    lea     rdx, [rel input_kbd_name]
    add     rdx, 31
    call    input_append
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Copy each device note. A note is optional and already newline-terminated.
input_gather_notes:
    push    rbx
    lea     rdi, [rel input_notes]
    mov     byte [rdi], 0
    lea     rdx, [rel input_notes + INPUT_NOTES_MAX - 1]
    lea     rbx, [rel input_table]
.walk:
    mov     r9, [rbx]
    test    r9, r9
    jz      .out
    mov     rsi, [r9 + InputDevice.note]
    test    rsi, rsi
    jz      .advance
    cmp     byte [rsi], 0
    je      .advance
    call    input_append
.advance:
    add     rbx, 8
    jmp     .walk
.out:
    pop     rbx
    ret

; rdi = dest, rsi = source, rdx = last writable byte. rdi ends on the NUL.
input_append:
    cmp     rdi, rdx
    jae     .stop
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .done
    inc     rsi
    inc     rdi
    jmp     input_append
.stop:
    mov     byte [rdi], 0
.done:
    ret

serial_probe:
    jmp     serial_is_present

serial_poll:
    jmp     serial_try_getc

section .data
align 8
serial_ops:
    dq serial_probe
    dq serial_poll

serial_name:
    db "serial", 0

align 8
serial_device:
    dq serial_ops
    dq serial_name
    db 0
    db 0
    times 6 db 0
    dq 0
    dq 0

input_table:
    dq ps2_device
    dq xhci_device
    dq serial_device
    dq 0

name_none:
    db "none", 0

section .bss
alignb 8
poll_cursor:
    resd 1
input_kbd_name:
    resb 32

input_notes:
    resb INPUT_NOTES_MAX
