; PS/2 keyboard behind the input bus.
; Every wait is bounded. A missing controller must not stall the banner.

bits 64
default rel

%include "input.inc"
%include "os_constants.inc"

section .text

global ps2_device

extern keymap_reset
extern keymap_feed_ps2
extern keymap_take
extern tsc_deadline_us
extern tsc_deadline_reached

ps2_probe:
    push    rbx
    mov     rbx, rdi
    in      al, PS2_STATUS
    cmp     al, 0xFF
    je      .absent
    call    ps2_flush
    mov     edi, 0xAD
    call    ps2_command
    mov     edi, 0xA7
    call    ps2_command
    call    ps2_flush
    call    ps2_read_config
    cmp     eax, -1
    je      .enable_only
    and     eax, ~0x12
    or      eax, 0x61
    mov     edi, eax
    call    ps2_write_config
    test    eax, eax
    jz      .enable_only
    mov     edi, 0xAE
    call    ps2_command
    call    ps2_flush
    mov     edi, 0xF4
    call    ps2_keyboard
    mov     rdi, [rbx + InputDevice.priv]
    call    keymap_reset
    mov     eax, 1
    jmp     .out
.enable_only:
    mov     edi, 0xAE
    call    ps2_command
.absent:
    xor     eax, eax
.out:
    pop     rbx
    ret

ps2_poll:
    push    rbx
    mov     rbx, rdi
    mov     rdi, [rbx + InputDevice.priv]
    call    keymap_take
    cmp     eax, -1
    jne     .out
    in      al, PS2_STATUS
    test    al, 0x01
    jz      .none
    test    al, 0x20
    jnz     .drain
    xor     eax, eax
    in      al, PS2_DATA
    movzx   esi, al
    mov     rdi, [rbx + InputDevice.priv]
    call    keymap_feed_ps2
    mov     rdi, [rbx + InputDevice.priv]
    call    keymap_take
    jmp     .out
.drain:
    in      al, PS2_DATA
.none:
    mov     eax, -1
.out:
    pop     rbx
    ret

; edi = command byte for port 0x64. eax = 1 when the controller accepted it.
ps2_command:
    call    ps2_wait_write
    test    eax, eax
    jz      .no
    mov     eax, edi
    out     PS2_STATUS, al
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; eax = config byte, or -1 on timeout.
ps2_read_config:
    mov     edi, 0x20
    call    ps2_command
    test    eax, eax
    jz      .no
    call    ps2_wait_read
    test    eax, eax
    jz      .no
    xor     eax, eax
    in      al, PS2_DATA
    ret
.no:
    mov     eax, -1
    ret

; edi = config byte. eax = 1 when it was written.
ps2_write_config:
    push    rbx
    mov     ebx, edi
    mov     edi, 0x60
    call    ps2_command
    test    eax, eax
    jz      .no
    call    ps2_wait_write
    test    eax, eax
    jz      .no
    mov     eax, ebx
    out     PS2_DATA, al
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     rbx
    ret

; edi = byte for the keyboard. eax = 1 on ACK.
ps2_keyboard:
    push    rbx
    push    r12
    mov     r12d, edi
    mov     ebx, 2
.retry:
    call    ps2_wait_write
    test    eax, eax
    jz      .no
    mov     eax, r12d
    out     PS2_DATA, al
    call    ps2_wait_read
    test    eax, eax
    jz      .no
    xor     eax, eax
    in      al, PS2_DATA
    cmp     al, 0xFA
    je      .yes
    cmp     al, 0xFE
    jne     .no
    dec     ebx
    jnz     .retry
.no:
    xor     eax, eax
    jmp     .out
.yes:
    mov     eax, 1
.out:
    pop     r12
    pop     rbx
    ret

ps2_wait_write:
    mov     edi, 100000
    call    tsc_deadline_us
    mov     r8, rax
.spin:
    in      al, PS2_STATUS
    test    al, 0x02
    jz      .ready
    mov     rdi, r8
    call    tsc_deadline_reached
    test    eax, eax
    jz      .spin
    xor     eax, eax
    ret
.ready:
    mov     eax, 1
    ret

ps2_wait_read:
    mov     edi, 100000
    call    tsc_deadline_us
    mov     r8, rax
.spin:
    in      al, PS2_STATUS
    test    al, 0x01
    jnz     .ready
    mov     rdi, r8
    call    tsc_deadline_reached
    test    eax, eax
    jz      .spin
    xor     eax, eax
    ret
.ready:
    mov     eax, 1
    ret

ps2_flush:
    mov     ecx, 16
.more:
    in      al, PS2_STATUS
    test    al, 0x01
    jz      .done
    in      al, PS2_DATA
    dec     ecx
    jnz     .more
.done:
    ret

section .data
align 8
ps2_ops:
    dq ps2_probe
    dq ps2_poll

ps2_name:
    db "ps/2", 0

align 8
ps2_device:
    dq ps2_ops
    dq ps2_name
    db 0
    db INPUT_F_KEYBOARD
    times 6 db 0
    dq ps2_map
    dq 0

section .bss
alignb 8
ps2_map:
    resb Keymap_size
