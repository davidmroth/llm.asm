; Walk a USB configuration descriptor. No controller calls.

bits 64
default rel

%include "usbdesc.inc"

section .text

global usb_find_boot_kbd
global usb_is_hub

; int32 usb_find_boot_kbd(desc, length, BootKbd*)
; rdi = descriptor, esi = length, rdx = result. eax = 1 when an interrupt-in
; boot keyboard endpoint was recorded.
usb_find_boot_kbd:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rdi
    mov     r13d, esi
    add     r12, r13
    mov     r13, rdx
    xor     eax, eax
    mov     ecx, BootKbd_size
    mov     rdi, r13
    cld
    rep     stosb
    xor     r14d, r14d
.walk:
    lea     rax, [rbx + 2]
    cmp     rax, r12
    ja      .finish
    movzx   ecx, byte [rbx]
    cmp     ecx, 2
    jb      .finish
    mov     rax, rbx
    add     rax, rcx
    cmp     rax, r12
    ja      .finish
    movzx   edx, byte [rbx + 1]
    cmp     edx, 2
    jne     .iface
    cmp     ecx, 6
    jb      .step
    mov     al, [rbx + 5]
    mov     [r13 + BootKbd.config], al
    jmp     .step
.iface:
    cmp     edx, 4
    jne     .endpoint
    xor     r14d, r14d
    cmp     ecx, 9
    jb      .step
    cmp     byte [rbx + 5], 3
    jne     .step
    cmp     byte [rbx + 6], 1
    jne     .step
    cmp     byte [rbx + 7], 1
    jne     .step
    mov     r14d, 1
    mov     al, [rbx + 2]
    mov     [r13 + BootKbd.interface], al
    jmp     .step
.endpoint:
    cmp     edx, 5
    jne     .step
    test    r14d, r14d
    jz      .step
    cmp     ecx, 7
    jb      .step
    mov     al, [rbx + 2]
    test    al, 0x80
    jz      .step
    mov     dl, [rbx + 3]
    and     dl, 3
    cmp     dl, 3
    jne     .step
    mov     [r13 + BootKbd.ep], al
    movzx   eax, word [rbx + 4]
    mov     [r13 + BootKbd.mps], ax
    mov     al, [rbx + 6]
    mov     [r13 + BootKbd.interval], al
    mov     eax, 1
    jmp     .out
.step:
    movzx   ecx, byte [rbx]
    add     rbx, rcx
    jmp     .walk
.finish:
    xor     eax, eax
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; int32 usb_is_hub(desc, length, device_class)
; edx = bDeviceClass. A device class of 9, or an interface class of 9, is a hub.
usb_is_hub:
    cmp     edx, 9
    je      .yes
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rdi
    mov     eax, esi
    add     r12, rax
.walk:
    lea     rax, [rbx + 2]
    cmp     rax, r12
    ja      .no
    movzx   ecx, byte [rbx]
    cmp     ecx, 2
    jb      .no
    mov     rax, rbx
    add     rax, rcx
    cmp     rax, r12
    ja      .no
    cmp     byte [rbx + 1], 4
    jne     .step
    cmp     ecx, 9
    jb      .step
    cmp     byte [rbx + 5], 9
    je      .yes_pop
.step:
    add     rbx, rcx
    jmp     .walk
.no:
    pop     r12
    pop     rbx
    xor     eax, eax
    ret
.yes_pop:
    pop     r12
    pop     rbx
.yes:
    mov     eax, 1
    ret
