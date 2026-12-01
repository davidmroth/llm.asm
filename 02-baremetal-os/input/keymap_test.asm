; Host checks for the pure keymap, PCI address, range, and descriptor code.
; Linked as a Linux x86-64 ELF. No libc.

bits 64
default rel

%include "input.inc"
%include "usbdesc.inc"
%include "xhci_caps.inc"

section .text

global _start

extern keymap_reset
extern keymap_feed_ps2
extern keymap_feed_hid
extern keymap_take
extern pci_config_address
extern ranges_overlap
extern usb_find_boot_kbd
extern usb_is_hub
extern xhci_scratch_count
extern xhci_scratch_fits
extern xhci_format_note

_start:
    call    test_ps2_letter
    call    test_ps2_shift
    call    test_ps2_break
    call    test_ps2_enter
    call    test_hid_letter
    call    test_hid_shift
    call    test_hid_ctrl
    call    test_hid_repeat
    call    test_hid_two
    call    test_hid_rollover
    call    test_pci
    call    test_ranges
    call    test_boot_kbd
    call    test_mouse
    call    test_hub
    call    test_scratch_count
    call    test_scratch_fits
    call    test_xhci_note
    lea     rsi, [rel ok_msg]
    mov     edx, ok_len
    mov     eax, 1
    mov     edi, 1
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall

test_ps2_letter:
    call    reset_map
    mov     esi, 0x1E
    call    feed_ps2
    call    take_map
    cmp     eax, 'a'
    jne     fail_ps2_letter
    ret
fail_ps2_letter:
    lea     rsi, [rel m_ps2_letter]
    mov     edx, m_ps2_letter_len
    jmp     fail

test_ps2_shift:
    call    reset_map
    mov     esi, 0x2A
    call    feed_ps2
    mov     esi, 0x1E
    call    feed_ps2
    call    take_map
    cmp     eax, 'A'
    jne     fail_ps2_shift
    ret
fail_ps2_shift:
    lea     rsi, [rel m_ps2_shift]
    mov     edx, m_ps2_shift_len
    jmp     fail

test_ps2_break:
    call    reset_map
    mov     esi, 0x9E
    call    feed_ps2
    call    take_map
    cmp     eax, -1
    jne     fail_ps2_break
    ret
fail_ps2_break:
    lea     rsi, [rel m_ps2_break]
    mov     edx, m_ps2_break_len
    jmp     fail

test_ps2_enter:
    call    reset_map
    mov     esi, 0xE0
    call    feed_ps2
    mov     esi, 0x1C
    call    feed_ps2
    call    take_map
    cmp     eax, 10
    jne     fail_ps2_enter
    ret
fail_ps2_enter:
    lea     rsi, [rel m_ps2_enter]
    mov     edx, m_ps2_enter_len
    jmp     fail

test_hid_letter:
    call    reset_map
    call    clear_report
    mov     byte [rel report + 2], 0x04
    call    feed_report
    call    take_map
    cmp     eax, 'a'
    jne     fail_hid_letter
    ret
fail_hid_letter:
    lea     rsi, [rel m_hid_letter]
    mov     edx, m_hid_letter_len
    jmp     fail

test_hid_shift:
    call    reset_map
    call    clear_report
    mov     byte [rel report], 0x02
    mov     byte [rel report + 2], 0x04
    call    feed_report
    call    take_map
    cmp     eax, 'A'
    jne     fail_hid_shift
    ret
fail_hid_shift:
    lea     rsi, [rel m_hid_shift]
    mov     edx, m_hid_shift_len
    jmp     fail

test_hid_ctrl:
    call    reset_map
    call    clear_report
    mov     byte [rel report], 0x01
    mov     byte [rel report + 2], 0x07
    call    feed_report
    call    take_map
    cmp     eax, 4
    jne     fail_hid_ctrl
    ret
fail_hid_ctrl:
    lea     rsi, [rel m_hid_ctrl]
    mov     edx, m_hid_ctrl_len
    jmp     fail

test_hid_repeat:
    call    reset_map
    call    clear_report
    mov     byte [rel report + 2], 0x04
    call    feed_report
    call    take_map
    cmp     eax, 'a'
    jne     fail_hid_repeat
    call    feed_report
    call    take_map
    cmp     eax, -1
    jne     fail_hid_repeat
    ret
fail_hid_repeat:
    lea     rsi, [rel m_hid_repeat]
    mov     edx, m_hid_repeat_len
    jmp     fail

test_hid_two:
    call    reset_map
    call    clear_report
    mov     byte [rel report + 2], 0x04
    mov     byte [rel report + 3], 0x05
    call    feed_report
    call    take_map
    cmp     eax, 'a'
    jne     fail_hid_two
    call    take_map
    cmp     eax, 'b'
    jne     fail_hid_two
    ret
fail_hid_two:
    lea     rsi, [rel m_hid_two]
    mov     edx, m_hid_two_len
    jmp     fail

test_hid_rollover:
    call    reset_map
    call    clear_report
    mov     byte [rel report + 2], 0x04
    call    feed_report
    call    take_map
    mov     ecx, 6
    lea     rdi, [rel report + 2]
    mov     al, 1
    cld
    rep     stosb
    call    feed_report
    call    clear_report
    mov     byte [rel report + 2], 0x05
    call    feed_report
    call    take_map
    cmp     eax, 'b'
    jne     fail_hid_roll
    ret
fail_hid_roll:
    lea     rsi, [rel m_hid_roll]
    mov     edx, m_hid_roll_len
    jmp     fail

test_pci:
    xor     edi, edi
    mov     esi, 2
    xor     edx, edx
    mov     ecx, 0x10
    call    pci_config_address
    cmp     eax, 0x80001010
    jne     fail_pci
    mov     edi, 1
    mov     esi, 31
    mov     edx, 7
    mov     ecx, 0x3C
    call    pci_config_address
    cmp     eax, 0x8001FF3C
    jne     fail_pci
    xor     edi, edi
    mov     esi, 32
    xor     edx, edx
    xor     ecx, ecx
    call    pci_config_address
    test    eax, eax
    jnz     fail_pci
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    mov     ecx, 0x3E
    call    pci_config_address
    cmp     eax, 0x8000003C
    jne     fail_pci
    ret
fail_pci:
    lea     rsi, [rel m_pci]
    mov     edx, m_pci_len
    jmp     fail

test_ranges:
    xor     edi, edi
    mov     esi, 10
    mov     edx, 10
    mov     ecx, 20
    call    ranges_overlap
    test    eax, eax
    jnz     fail_ranges
    xor     edi, edi
    mov     esi, 10
    mov     edx, 9
    mov     ecx, 12
    call    ranges_overlap
    cmp     eax, 1
    jne     fail_ranges
    mov     edi, 5
    mov     esi, 5
    xor     edx, edx
    mov     ecx, 10
    call    ranges_overlap
    test    eax, eax
    jnz     fail_ranges
    ret
fail_ranges:
    lea     rsi, [rel m_ranges]
    mov     edx, m_ranges_len
    jmp     fail

test_boot_kbd:
    lea     rdi, [rel kbd_desc]
    mov     esi, kbd_desc_len
    lea     rdx, [rel found]
    call    usb_find_boot_kbd
    cmp     eax, 1
    jne     fail_kbd
    cmp     byte [rel found + BootKbd.config], 1
    jne     fail_kbd
    cmp     byte [rel found + BootKbd.interface], 0
    jne     fail_kbd
    cmp     byte [rel found + BootKbd.ep], 0x81
    jne     fail_kbd
    cmp     byte [rel found + BootKbd.interval], 10
    jne     fail_kbd
    cmp     word [rel found + BootKbd.mps], 8
    jne     fail_kbd
    ret
fail_kbd:
    lea     rsi, [rel m_kbd]
    mov     edx, m_kbd_len
    jmp     fail

test_mouse:
    lea     rdi, [rel mouse_desc]
    mov     esi, mouse_desc_len
    lea     rdx, [rel found]
    call    usb_find_boot_kbd
    test    eax, eax
    jnz     fail_mouse
    ret
fail_mouse:
    lea     rsi, [rel m_mouse]
    mov     edx, m_mouse_len
    jmp     fail

test_hub:
    xor     edi, edi
    xor     esi, esi
    mov     edx, 9
    call    usb_is_hub
    cmp     eax, 1
    jne     fail_hub
    lea     rdi, [rel hub_iface]
    mov     esi, hub_iface_len
    xor     edx, edx
    call    usb_is_hub
    cmp     eax, 1
    jne     fail_hub
    ret
fail_hub:
    lea     rsi, [rel m_hub]
    mov     edx, m_hub_len
    jmp     fail

test_scratch_count:
    xor     edi, edi
    call    xhci_scratch_count
    test    eax, eax
    jnz     fail_scratch
    mov     edi, (1 << 21)
    call    xhci_scratch_count
    cmp     eax, 32
    jne     fail_scratch
    mov     edi, (1 << 21) | (2 << 27)
    call    xhci_scratch_count
    cmp     eax, 34
    jne     fail_scratch
    mov     edi, (16 << 27)
    call    xhci_scratch_count
    cmp     eax, 16
    jne     fail_scratch
    mov     edi, (31 << 21) | (31 << 27)
    call    xhci_scratch_count
    cmp     eax, 1023
    jne     fail_scratch
    ret
fail_scratch:
    lea     rsi, [rel m_scratch]
    mov     edx, m_scratch_len
    jmp     fail

test_scratch_fits:
    xor     edi, edi
    call    xhci_scratch_fits
    cmp     eax, 1
    jne     fail_fits
    mov     edi, 34
    call    xhci_scratch_fits
    cmp     eax, 1
    jne     fail_fits
    mov     edi, XHCI_SCRATCH_MAX
    call    xhci_scratch_fits
    cmp     eax, 1
    jne     fail_fits
    mov     edi, XHCI_SCRATCH_MAX + 1
    call    xhci_scratch_fits
    test    eax, eax
    jnz     fail_fits
    ret
fail_fits:
    lea     rsi, [rel m_fits]
    mov     edx, m_fits_len
    jmp     fail

test_xhci_note:
    call    clear_note
    mov     eax, 0x14
    shl     eax, 11
    mov     [rel note_rec + XhciNote.bdf], eax
    mov     rax, 0xFED00000
    mov     [rel note_rec + XhciNote.bar], rax
    mov     dword [rel note_rec + XhciNote.scratch], 34
    mov     dword [rel note_rec + XhciNote.ports], 1
    mov     dword [rel note_rec + XhciNote.reason], XHCI_NOTE_EMPTY
    lea     rsi, [rel expect_empty]
    call    expect_note
    call    clear_note
    mov     dword [rel note_rec + XhciNote.reason], XHCI_NOTE_NONE
    lea     rsi, [rel expect_none]
    call    expect_note
    call    clear_note
    mov     eax, 0x0d
    shl     eax, 11
    mov     [rel note_rec + XhciNote.bdf], eax
    mov     rax, 0x100000000
    mov     [rel note_rec + XhciNote.bar], rax
    mov     dword [rel note_rec + XhciNote.scratch], 1024
    mov     dword [rel note_rec + XhciNote.ports], 0
    mov     dword [rel note_rec + XhciNote.reason], XHCI_NOTE_OVER
    lea     rsi, [rel expect_over]
    call    expect_note
    ret

; rsi = expected line. The formatted note must match it, including the newline.
expect_note:
    push    rsi
    lea     rdi, [rel note_rec]
    lea     rsi, [rel note_line]
    lea     rdx, [rel note_line + 128]
    call    xhci_format_note
    pop     rsi
    lea     rdi, [rel note_line]
    call    cstr_eq
    test    eax, eax
    jz      fail_note
    ret
fail_note:
    lea     rdi, [rel note_line]
    call    cstr_len
    mov     edx, eax
    lea     rsi, [rel note_line]
    mov     eax, 1
    mov     edi, 2
    syscall
    lea     rsi, [rel m_note]
    mov     edx, m_note_len
    jmp     fail

clear_note:
    lea     rdi, [rel note_rec]
    mov     ecx, XhciNote_size
    xor     eax, eax
    cld
    rep     stosb
    ret

cstr_eq:
    mov     al, [rdi]
    cmp     al, [rsi]
    jne     .no
    test    al, al
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     cstr_eq
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

cstr_len:
    xor     eax, eax
.more:
    cmp     byte [rdi + rax], 0
    je      .done
    inc     eax
    jmp     .more
.done:
    ret

reset_map:
    lea     rdi, [rel km]
    jmp     keymap_reset

feed_ps2:
    lea     rdi, [rel km]
    jmp     keymap_feed_ps2

feed_report:
    lea     rdi, [rel km]
    lea     rsi, [rel report]
    jmp     keymap_feed_hid

take_map:
    lea     rdi, [rel km]
    jmp     keymap_take

clear_report:
    push    rdi
    lea     rdi, [rel report]
    xor     eax, eax
    mov     ecx, 8
    cld
    rep     stosb
    pop     rdi
    ret

fail:
    mov     eax, 1
    mov     edi, 2
    syscall
    mov     eax, 60
    mov     edi, 1
    syscall

section .rodata

ok_msg:
    db "keymap: ok", 10
ok_len equ $ - ok_msg

m_ps2_letter: db "ps2 letter", 10
m_ps2_letter_len equ $ - m_ps2_letter
m_ps2_shift: db "ps2 shift", 10
m_ps2_shift_len equ $ - m_ps2_shift
m_ps2_break: db "ps2 break", 10
m_ps2_break_len equ $ - m_ps2_break
m_ps2_enter: db "ps2 enter", 10
m_ps2_enter_len equ $ - m_ps2_enter
m_hid_letter: db "hid letter", 10
m_hid_letter_len equ $ - m_hid_letter
m_hid_shift: db "hid shift", 10
m_hid_shift_len equ $ - m_hid_shift
m_hid_ctrl: db "hid ctrl", 10
m_hid_ctrl_len equ $ - m_hid_ctrl
m_hid_repeat: db "hid repeat", 10
m_hid_repeat_len equ $ - m_hid_repeat
m_hid_two: db "hid two", 10
m_hid_two_len equ $ - m_hid_two
m_hid_roll: db "hid rollover", 10
m_hid_roll_len equ $ - m_hid_roll
m_pci: db "pci address", 10
m_pci_len equ $ - m_pci
m_ranges: db "ranges", 10
m_ranges_len equ $ - m_ranges
m_kbd: db "boot kbd", 10
m_kbd_len equ $ - m_kbd
m_mouse: db "mouse", 10
m_mouse_len equ $ - m_mouse
m_hub: db "hub", 10
m_hub_len equ $ - m_hub
m_scratch: db "scratch count", 10
m_scratch_len equ $ - m_scratch
m_fits: db "scratch fit", 10
m_fits_len equ $ - m_fits
m_note: db "xhci note", 10
m_note_len equ $ - m_note

expect_empty:
    db "asm-llm: xhci 00:14.0 bar 00000000fed00000 sp 34 ports 00000001 empty", 10, 0
expect_none:
    db "asm-llm: xhci none", 10, 0
expect_over:
    db "asm-llm: xhci 00:0d.0 bar 0000000100000000 sp 1024 ports 00000000 over", 10, 0

kbd_desc:
    db 9, 2, 25, 0, 1, 1, 0, 0x80, 50
    db 9, 4, 0, 0, 1, 3, 1, 1, 0
    db 7, 5, 0x81, 3, 8, 0, 10
kbd_desc_len equ $ - kbd_desc

mouse_desc:
    db 9, 2, 25, 0, 1, 1, 0, 0x80, 50
    db 9, 4, 0, 0, 1, 3, 1, 2, 0
    db 7, 5, 0x81, 3, 8, 0, 10
mouse_desc_len equ $ - mouse_desc

hub_iface:
    db 9, 4, 0, 0, 0, 9, 0, 0, 0
hub_iface_len equ $ - hub_iface

section .bss
alignb 8
km:      resb Keymap_size
report:  resb 8
found:   resb BootKbd_size
note_rec: resb XhciNote_size
note_line: resb 128
