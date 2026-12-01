; PCI configuration-mechanism address. No port I/O, so the host test can call it.

bits 64
default rel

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
