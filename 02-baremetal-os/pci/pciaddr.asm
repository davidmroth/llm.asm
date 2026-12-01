; Pure PCI arithmetic: configuration-mechanism addresses and BAR decoding.
; No port I/O, so the host test can call every routine here.

bits 64
default rel

; A device register window smaller than this is not a controller BAR, and one
; larger than this is not mapped by the 2 MiB uncacheable mapper.
%define PCI_BAR_MIN_BYTES   0x100
%define PCI_BAR_MAX_BYTES   0x1000000

section .text

; uint32 pci_config_address(bus, dev, func, offset)
; edi, esi, edx, ecx. Returns 0 when the location cannot exist.
global pci_config_address
pci_config_address:
    cmp     edi, 255
    ja      .bad
    cmp     esi, 31
    ja      .bad
    cmp     edx, 7
    ja      .bad
    mov     eax, edi
    shl     eax, 16
    mov     r8d, esi
    shl     r8d, 11
    or      eax, r8d
    mov     r8d, edx
    shl     r8d, 8
    or      eax, r8d
    and     ecx, 0xFC
    or      eax, ecx
    or      eax, 0x80000000
    ret
.bad:
    xor     eax, eax
    ret

; eax = 1 when the BAR low dword announces a 64-bit memory BAR.
; edi = BAR low dword.
global pci_bar_is_wide
pci_bar_is_wide:
    mov     eax, edi
    and     eax, 7
    cmp     eax, 4
    sete    al
    movzx   eax, al
    ret

; Decode one memory BAR from its programmed value and its sizing mask.
; edi = BAR low dword, esi = BAR high dword (ignored for a 32-bit BAR),
; edx = low dword read back after writing all ones, ecx = high dword likewise.
; rax = physical base, rdx = window bytes. Both 0 when the BAR is I/O space,
; unprogrammed, misaligned, or outside PCI_BAR_MIN_BYTES..PCI_BAR_MAX_BYTES.
global pci_bar_span
pci_bar_span:
    test    edi, 1
    jnz     .none
    mov     r8d, edi
    and     r8d, 6
    cmp     r8d, 4
    je      .wide
    test    r8d, r8d
    jnz     .none
    xor     esi, esi
    mov     ecx, 0xFFFFFFFF
.wide:
    mov     eax, edi
    and     eax, 0xFFFFFFF0
    shl     rsi, 32
    or      rax, rsi
    jz      .none
    mov     r9d, edx
    and     r9d, 0xFFFFFFF0
    shl     rcx, 32
    or      r9, rcx
    ; The lowest writable address bit is the window size.
    mov     rdx, r9
    neg     rdx
    and     rdx, r9
    cmp     rdx, PCI_BAR_MIN_BYTES
    jb      .none
    cmp     rdx, PCI_BAR_MAX_BYTES
    ja      .none
    lea     r8, [rdx - 1]
    test    rax, r8
    jnz     .none
    ret
.none:
    xor     eax, eax
    xor     edx, edx
    ret
