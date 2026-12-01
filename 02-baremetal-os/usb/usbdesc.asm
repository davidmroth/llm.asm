; Walk a USB configuration descriptor. No controller calls.

bits 64
default rel

%include "usbdesc.inc"

section .text

global usb_find_boot_kbd
global usb_is_hub

; int32 usb_find_boot_kbd(desc, length, BootKbd*)
; rdi = descriptor, esi = length, rdx = result. eax = 1 when an interrupt-in
; HID keyboard endpoint (Class=3, Protocol=1) was recorded.
; Prefers SubClass=1 (Boot Interface) over SubClass=0 (Report-only HID keyboard)
; on composite devices that expose multiple keyboard interfaces, and masks
; wMaxPacketSize with 0x07FF.
usb_find_boot_kbd:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rdi
    mov     eax, esi
    add     r12, rax                    ; r12 = end
    mov     r13, rdx                    ; r13 = BootKbd*
    xor     eax, eax
    mov     ecx, BootKbd_size
    mov     rdi, r13
    cld
    rep     stosb
    xor     r14d, r14d                  ; cur_tier: 0=none, 1=3/*/1, 2=3/1/1
    xor     r15d, r15d                  ; best_tier: 0=none, 1=fallback, 2=boot
    xor     r8d, r8d                    ; cur_config
    xor     r9d, r9d                    ; cur_interface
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
    cmp     edx, 2                      ; Configuration descriptor
    jne     .iface
    cmp     ecx, 6
    jb      .step
    movzx   r8d, byte [rbx + 5]
    jmp     .step
.iface:
    cmp     edx, 4                      ; Interface descriptor
    jne     .endpoint
    xor     r14d, r14d
    cmp     ecx, 9
    jb      .step
    cmp     byte [rbx + 5], 3           ; HID class (3)
    jne     .step
    cmp     byte [rbx + 7], 1           ; Keyboard protocol (1)
    jne     .step
    movzx   r9d, byte [rbx + 2]
    mov     r14d, 1
    cmp     byte [rbx + 6], 1           ; Boot subclass (1) preferred
    jne     .step
    mov     r14d, 2
    jmp     .step
.endpoint:
    cmp     edx, 5                      ; Endpoint descriptor
    jne     .step
    cmp     r14d, r15d
    jbe     .step                       ; only upgrade if strictly better tier
    cmp     ecx, 7
    jb      .step
    mov     al, [rbx + 2]
    test    al, 0x80                    ; IN endpoint
    jz      .step
    mov     dl, [rbx + 3]
    and     dl, 3
    cmp     dl, 3                       ; Interrupt transfer type
    jne     .step
    mov     [r13 + BootKbd.config], r8b
    mov     [r13 + BootKbd.interface], r9b
    mov     [r13 + BootKbd.ep], al
    movzx   eax, word [rbx + 4]
    and     eax, 0x07FF                 ; strip HS burst multiplier bits 12:11
    mov     [r13 + BootKbd.mps], ax
    mov     al, [rbx + 6]
    mov     [r13 + BootKbd.interval], al
    mov     r15d, r14d
    xor     r14d, r14d                  ; matched this interface's first intr-IN EP
    cmp     r15d, 2
    je      .found
.step:
    movzx   ecx, byte [rbx]
    add     rbx, rcx
    jmp     .walk
.finish:
    test    r15d, r15d
    jnz     .found
    xor     eax, eax
    jmp     .out
.found:
    mov     eax, 1
.out:
    pop     r15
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
