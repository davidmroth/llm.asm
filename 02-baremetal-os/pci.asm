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
    call    pci_read32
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
; Memory decoding is off while the BAR is sized, then left enabled.
pci_read_bar0:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    mov     esi, 0x04
    call    pci_read32
    mov     r12d, eax
    mov     edx, eax
    and     edx, ~2
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_write32
    mov     edi, ebx
    mov     esi, 0x10
    call    pci_read32
    mov     r13d, eax
    test    r13b, 1
    jnz     .restore
    mov     eax, r13d
    and     eax, 6
    xor     r15d, r15d
    cmp     eax, 4
    jne     .got_hi
    mov     r15d, 1
    mov     edi, ebx
    mov     esi, 0x14
    call    pci_read32
    mov     r14d, eax
.got_hi:
    mov     edi, ebx
    mov     esi, 0x10
    mov     edx, 0xFFFFFFFF
    call    pci_write32
    test    r15d, r15d
    jz      .wrote_mask
    mov     edi, ebx
    mov     esi, 0x14
    mov     edx, 0xFFFFFFFF
    call    pci_write32
.wrote_mask:
    mov     edi, ebx
    mov     esi, 0x10
    call    pci_read32
    mov     r8d, eax
    xor     r9d, r9d
    test    r15d, r15d
    jz      .have_mask
    mov     edi, ebx
    mov     esi, 0x14
    call    pci_read32
    mov     r9d, eax
.have_mask:
    mov     edi, ebx
    mov     esi, 0x10
    mov     edx, r13d
    call    pci_write32
    test    r15d, r15d
    jz      .bars_back
    mov     edi, ebx
    mov     esi, 0x14
    mov     edx, r14d
    call    pci_write32
.bars_back:
    mov     edx, r12d
    or      edx, 6
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_write32
    mov     eax, r13d
    and     eax, 0xFFFFFFF0
    xor     edx, edx
    test    r15d, r15d
    jz      .phys_ready
    mov     rdx, r14
    shl     rdx, 32
.phys_ready:
    or      rax, rdx
    test    rax, rax
    jz      .fail
    mov     r10, rax
    mov     eax, r8d
    and     eax, 0xFFFFFFF0
    test    r15d, r15d
    jz      .size32
    mov     rdx, r9
    shl     rdx, 32
    or      rax, rdx
    not     rax
    add     rax, 1
    jmp     .sized
.size32:
    not     eax
    add     eax, 1
    mov     eax, eax
.sized:
    test    rax, rax
    jz      .fail
    cmp     rax, 0x100
    jb      .fail
    cmp     rax, 0x1000000
    ja      .fail
    mov     rdx, rax
    mov     rax, r10
    jmp     .out
.restore:
    mov     edx, r12d
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_write32
.fail:
    xor     eax, eax
    xor     edx, edx
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
