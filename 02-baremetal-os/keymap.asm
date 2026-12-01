; Keymap turns PS/2 set-1 bytes and HID boot reports into ASCII.
; It does not touch a port. Drivers feed it; the bus takes one byte at a time.

bits 64
default rel

%include "input.inc"

section .text

global keymap_reset
global keymap_feed_ps2
global keymap_feed_hid
global keymap_take

; void keymap_reset(Keymap* rdi)
keymap_reset:
    push    rdi
    xor     eax, eax
    mov     ecx, Keymap_size
    cld
    rep     stosb
    pop     rdi
    ret

; int32 keymap_take(Keymap* rdi) -> byte, or -1 when the queue is empty
keymap_take:
    movzx   ecx, byte [rdi + Keymap.head]
    movzx   edx, byte [rdi + Keymap.tail]
    cmp     ecx, edx
    je      .empty
    movzx   eax, byte [rdi + Keymap.q + rcx]
    inc     ecx
    and     ecx, 7
    mov     [rdi + Keymap.head], cl
    ret
.empty:
    mov     eax, -1
    ret

; void keymap_feed_ps2(Keymap* rdi, uint8 esi)
keymap_feed_ps2:
    push    rbx
    mov     rbx, rdi
    movzx   esi, sil
    cmp     byte [rbx + Keymap.skip], 0
    je      .no_skip
    dec     byte [rbx + Keymap.skip]
    jmp     .done
.no_skip:
    cmp     esi, 0xE1
    jne     .no_e1
    mov     byte [rbx + Keymap.skip], 5
    jmp     .done
.no_e1:
    cmp     esi, 0xE0
    jne     .no_e0
    mov     byte [rbx + Keymap.e0], 1
    jmp     .done
.no_e0:
    cmp     byte [rbx + Keymap.e0], 0
    je      .normal
    mov     byte [rbx + Keymap.e0], 0
    cmp     esi, 0x1D
    je      .ctrl_on
    cmp     esi, 0x9D
    je      .ctrl_off
    cmp     esi, 0x1C
    je      .enter
    cmp     esi, 0x35
    je      .slash
    jmp     .done
.normal:
    cmp     esi, 0x2A
    je      .shift_on
    cmp     esi, 0x36
    je      .shift_on
    cmp     esi, 0xAA
    je      .shift_off
    cmp     esi, 0xB6
    je      .shift_off
    cmp     esi, 0x1D
    je      .ctrl_on
    cmp     esi, 0x9D
    je      .ctrl_off
    test    esi, 0x80
    jnz     .done
    mov     rdi, rbx
    call    keymap_emit_set1
    jmp     .done
.shift_on:
    mov     byte [rbx + Keymap.shift], 1
    jmp     .done
.shift_off:
    mov     byte [rbx + Keymap.shift], 0
    jmp     .done
.ctrl_on:
    mov     byte [rbx + Keymap.ctrl], 1
    jmp     .done
.ctrl_off:
    mov     byte [rbx + Keymap.ctrl], 0
    jmp     .done
.enter:
    mov     esi, 10
    jmp     .push_byte
.slash:
    mov     esi, '/'
    cmp     byte [rbx + Keymap.shift], 0
    je      .push_byte
    mov     esi, '?'
.push_byte:
    mov     rdi, rbx
    call    keymap_push
.done:
    mov     rdi, rbx
    pop     rbx
    ret

; void keymap_feed_hid(Keymap* rdi, const uint8 report[8] rsi)
keymap_feed_hid:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    cmp     byte [r12 + 2], 1
    jne     .scan
    xor     ecx, ecx
.roll:
    cmp     ecx, 6
    jae     .done
    cmp     byte [r12 + 2 + rcx], 1
    jne     .scan
    inc     ecx
    jmp     .roll
.scan:
    xor     ecx, ecx
.next_usage:
    cmp     ecx, 6
    jae     .store
    movzx   eax, byte [r12 + 2 + rcx]
    test    eax, eax
    jz      .step
    xor     edx, edx
.seen:
    cmp     edx, 6
    jae     .fresh
    movzx   r8d, byte [rbx + Keymap.hid_keys + rdx]
    cmp     r8d, eax
    je      .step
    inc     edx
    jmp     .seen
.fresh:
    push    rcx
    mov     rdi, rbx
    mov     esi, eax
    movzx   edx, byte [r12]
    call    keymap_emit_usage
    pop     rcx
.step:
    inc     ecx
    jmp     .next_usage
.store:
    mov     al, [r12]
    mov     [rbx + Keymap.hid_mods], al
    xor     ecx, ecx
.copy:
    cmp     ecx, 6
    jae     .done
    mov     al, [r12 + 2 + rcx]
    mov     [rbx + Keymap.hid_keys + rcx], al
    inc     ecx
    jmp     .copy
.done:
    mov     rdi, rbx
    pop     r12
    pop     rbx
    ret

; esi = set-1 make index. Shift and ctrl live in the keymap.
keymap_emit_set1:
    cmp     byte [rdi + Keymap.shift], 0
    jne     .shifted
    lea     r8, [rel ps2_norm]
    jmp     .load
.shifted:
    lea     r8, [rel ps2_shift]
.load:
    movzx   eax, byte [r8 + rsi]
    cmp     byte [rdi + Keymap.ctrl], 0
    je      .queue
    mov     edx, 1
    jmp     keymap_queue_ctrl
.queue:
    test    eax, eax
    jz      .ret
    mov     esi, eax
    jmp     keymap_push
.ret:
    ret

; esi = HID usage, edx = modifier byte
keymap_emit_usage:
    cmp     esi, 0x67
    ja      .ret
    test    edx, 0x22
    jnz     .shifted
    lea     r8, [rel hid_norm]
    jmp     .load
.shifted:
    lea     r8, [rel hid_shift]
.load:
    movzx   eax, byte [r8 + rsi]
    test    edx, 0x11
    jz      .plain
    mov     edx, 1
    jmp     keymap_queue_ctrl
.plain:
    test    eax, eax
    jz      .ret
    mov     esi, eax
    jmp     keymap_push
.ret:
    ret

; eax = translated byte, edx = 1 when control should fold letters
keymap_queue_ctrl:
    test    eax, eax
    jz      .ret
    test    edx, edx
    jz      .push
    mov     cl, al
    cmp     cl, 'A'
    jb      .lower
    cmp     cl, 'Z'
    ja      .lower
    or      cl, 0x20
.lower:
    cmp     cl, 'a'
    jb      .push
    cmp     cl, 'z'
    ja      .push
    and     cl, 0x1F
    movzx   esi, cl
    jmp     keymap_push
.push:
    mov     esi, eax
    jmp     keymap_push
.ret:
    ret

; esi = byte to enqueue. Drops the byte when the queue is full.
keymap_push:
    movzx   ecx, byte [rdi + Keymap.tail]
    movzx   edx, byte [rdi + Keymap.head]
    lea     eax, [rcx + 1]
    and     eax, 7
    cmp     eax, edx
    je      .full
    mov     [rdi + Keymap.q + rcx], sil
    mov     [rdi + Keymap.tail], al
.full:
    ret

section .rodata
align 16

ps2_norm:
    db 0,   27,  '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '-', '=', 8,   9
    db 'q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p', '[', ']', 10,  0,   'a', 's'
    db 'd', 'f', 'g', 'h', 'j', 'k', 'l', ';', "'", '`', 0,   '\', 'z', 'x', 'c', 'v'
    db 'b', 'n', 'm', ',', '.', '/', 0,   '*', 0,   ' ', 0,   0,   0,   0,   0,   0
    times 64 db 0

ps2_shift:
    db 0,   27,  '!', '@', '#', '$', '%', '^', '&', '*', '(', ')', '_', '+', 8,   9
    db 'Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P', '{', '}', 10,  0,   'A', 'S'
    db 'D', 'F', 'G', 'H', 'J', 'K', 'L', ':', '"', '~', 0,   '|', 'Z', 'X', 'C', 'V'
    db 'B', 'N', 'M', '<', '>', '?', 0,   '*', 0,   ' ', 0,   0,   0,   0,   0,   0
    times 64 db 0

hid_norm:
    times 4 db 0
    db "abcdefghijklmnopqrstuvwxyz"
    db "1234567890"
    db 10, 27, 8, 9, ' '
    db '-', '=', '[', ']', 0x5C, 0, ';', "'", '`', ',', '.', '/'
    times (0x68 - 0x39) db 0

hid_shift:
    times 4 db 0
    db "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    db "!@#$%^&*()"
    db 10, 27, 8, 9, ' '
    db '_', '+', '{', '}', '|', 0, ':', '"', '~', '<', '>', '?'
    times (0x68 - 0x39) db 0
