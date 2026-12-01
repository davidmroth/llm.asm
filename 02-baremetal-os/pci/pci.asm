; PCI configuration mechanism #1. Used to find the xHCI controller and its BAR.

bits 64
default rel

section .text

global pci_find_class
global pci_find_class_from
global pci_read32
global pci_write32
global pci_enable_mem
global pci_read_bar0

extern pci_config_address
extern pci_bar_is_wide
extern pci_bar_span

; int64 pci_find_class(uint32 class24 in edi) -> packed bdf, or -1
pci_find_class:
    mov     esi, -1
    jmp     pci_find_class_from

; edi = class24. esi = previous packed bdf, or -1 to start at 00:00.0.
; A laptop often has the keyboard behind the second xHCI, so the scan resumes.
pci_find_class_from:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r14d, esi
    xor     ebx, ebx
.bus:
    cmp     ebx, 256
    jae     .miss
    xor     r13d, r13d
.dev:
    cmp     r13d, 32
    jae     .next_bus
    mov     edi, ebx
    mov     esi, r13d
    xor     edx, edx
    call    pci_pack
    mov     edi, eax
    xor     esi, esi
    call    pci_read32
    cmp     eax, 0xFFFFFFFF
    je      .next_dev
    mov     edi, ebx
    mov     esi, r13d
    xor     edx, edx
    call    pci_pack
    mov     edi, eax
    mov     esi, 0x0C
    call    pci_read32
    test    eax, (1 << 23)
    setnz   cl
    movzx   ecx, cl
    shl     ecx, 3
    mov     edx, 1
    test    ecx, ecx
    cmovnz  edx, ecx
    xor     ecx, ecx
.func:
    cmp     ecx, edx
    jae     .next_dev
    mov     edi, ebx
    mov     esi, r13d
    push    rdx
    mov     edx, ecx
    call    pci_pack
    pop     rdx
    cmp     r14d, -1
    je      .read_class
    cmp     eax, r14d
    jbe     .skip_func
.read_class:
    mov     edi, eax
    mov     esi, 0x08
    push    rcx
    push    rdx
    call    pci_read32
    pop     rdx
    pop     rcx
    shr     eax, 8
    cmp     eax, r12d
    je      .hit
.skip_func:
    inc     ecx
    jmp     .func
.next_dev:
    inc     r13d
    jmp     .dev
.next_bus:
    inc     ebx
    jmp     .bus
.hit:
    mov     edi, ebx
    mov     esi, r13d
    mov     edx, ecx
    call    pci_pack
    jmp     .out
.miss:
    mov     eax, -1
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; edi = bus, esi = dev, edx = func -> eax packed like a config address with offset 0
pci_pack:
    shl     edi, 16
    shl     esi, 11
    shl     edx, 8
    mov     eax, edi
    or      eax, esi
    or      eax, edx
    ret

; eax = dword at (edi = packed bdf, esi = offset)
pci_read32:
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12d, esi
    call    pci_unpack
    mov     ecx, r12d
    call    pci_config_address
    test    eax, eax
    jz      .bad
    mov     dx, 0xCF8
    out     dx, eax
    mov     dx, 0xCFC
    in      eax, dx
    jmp     .out
.bad:
    mov     eax, 0xFFFFFFFF
.out:
    pop     r12
    pop     rbx
    ret

; edi = packed bdf, esi = offset, edx = value
pci_write32:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12d, esi
    mov     r13d, edx
    call    pci_unpack
    mov     ecx, r12d
    call    pci_config_address
    test    eax, eax
    jz      .out
    mov     dx, 0xCF8
    out     dx, eax
    mov     dx, 0xCFC
    mov     eax, r13d
    out     dx, eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ebx = packed bdf. Leaves bus in edi, dev in esi, func in edx.
pci_unpack:
    mov     eax, ebx
    shr     eax, 16
    and     eax, 0xFF
    mov     edi, eax
    mov     eax, ebx
    shr     eax, 11
    and     eax, 31
    mov     esi, eax
    mov     eax, ebx
    shr     eax, 8
    and     eax, 7
    mov     edx, eax
    ret

; edi = packed bdf. Sets memory space and bus master.
pci_enable_mem:
    push    rbx
    mov     ebx, edi
    mov     esi, 0x04
    call    pci_read32
    or      eax, 0x06
    mov     edx, eax
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_write32
    pop     rbx
    ret

; edi = packed bdf. rax = BAR0 physical address, rdx = size. Both 0 on failure.
; Memory decoding is off while the BAR is sized. A usable BAR leaves memory
; decoding and bus mastering on; anything else gets its command word back.
;
; Every value lives in a callee-saved register. The config helpers are free to
; use the scratch registers, and the sizing mask has to survive those calls.
pci_read_bar0:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     ebx, edi
    call    pci_bar0_decode_off
    call    pci_bar0_read_pair
    call    pci_bar0_size_pair
    call    pci_bar0_write_pair
    mov     edi, r13d
    mov     esi, r14d
    mov     edx, r15d
    mov     ecx, ebp
    call    pci_bar_span
    mov     r13, rax
    mov     r14, rdx
    mov     edx, r12d
    test    rax, rax
    jz      .command
    or      edx, 0x06
.command:
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_write32
    mov     rax, r13
    mov     rdx, r14
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ebx = packed bdf. r12d = command word as found. Memory decoding goes off.
pci_bar0_decode_off:
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_read32
    mov     r12d, eax
    mov     edx, eax
    and     edx, ~2
    mov     edi, ebx
    mov     esi, 0x04
    jmp     pci_write32

; ebx = packed bdf. r13d = BAR0 low dword, r14d = high dword (0 when 32-bit).
pci_bar0_read_pair:
    mov     edi, ebx
    mov     esi, 0x10
    call    pci_read32
    mov     r13d, eax
    xor     r14d, r14d
    mov     edi, r13d
    call    pci_bar_is_wide
    test    eax, eax
    jz      .out
    mov     edi, ebx
    mov     esi, 0x14
    call    pci_read32
    mov     r14d, eax
.out:
    ret

; ebx = packed bdf, r13d = BAR0 low dword.
; r15d = low sizing mask, ebp = high sizing mask (0 when 32-bit).
pci_bar0_size_pair:
    mov     edi, ebx
    mov     esi, 0x10
    mov     edx, 0xFFFFFFFF
    call    pci_write32
    mov     edi, ebx
    mov     esi, 0x10
    call    pci_read32
    mov     r15d, eax
    xor     ebp, ebp
    mov     edi, r13d
    call    pci_bar_is_wide
    test    eax, eax
    jz      .out
    mov     edi, ebx
    mov     esi, 0x14
    mov     edx, 0xFFFFFFFF
    call    pci_write32
    mov     edi, ebx
    mov     esi, 0x14
    call    pci_read32
    mov     ebp, eax
.out:
    ret

; ebx = packed bdf. Puts r13d and r14d back into BAR0.
pci_bar0_write_pair:
    mov     edi, ebx
    mov     esi, 0x10
    mov     edx, r13d
    call    pci_write32
    mov     edi, r13d
    call    pci_bar_is_wide
    test    eax, eax
    jz      .out
    mov     edi, ebx
    mov     esi, 0x14
    mov     edx, r14d
    call    pci_write32
.out:
    ret
