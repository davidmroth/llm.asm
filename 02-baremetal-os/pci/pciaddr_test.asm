; Host checks for the pure BAR decode in pciaddr.asm.
; Linked into the keymap-check binary; host_test_fail prints and exits 1.

bits 64
default rel

section .text

global test_pci_bar

extern pci_bar_span
extern pci_bar_is_wide
extern host_test_fail

test_pci_bar:
    call    test_it_decodes_a_64bit_bar_above_4g
    call    test_it_decodes_a_32bit_bar
    call    test_it_sizes_from_the_lowest_writable_bit
    call    test_it_rejects_io_space
    call    test_it_rejects_an_unprogrammed_bar
    call    test_it_rejects_a_window_the_mapper_cannot_take
    call    test_it_rejects_a_base_that_is_not_size_aligned
    call    test_it_tells_wide_bars_apart
    ret

; Intel Raptor Lake places the xHCI BAR above 4 GiB. 64 KiB window.
test_it_decodes_a_64bit_bar_above_4g:
    mov     edi, 0x3D1C0004
    mov     esi, 0x00000060
    mov     edx, 0xFFFF0004
    mov     ecx, 0xFFFFFFFF
    call    pci_bar_span
    mov     rcx, 0x000000603D1C0000
    cmp     rax, rcx
    jne     fail_bar
    cmp     rdx, 0x10000
    jne     fail_bar
    ret

; A 32-bit BAR ignores whatever the next config dword holds.
test_it_decodes_a_32bit_bar:
    mov     edi, 0xFEBF0000
    mov     esi, 0xDEADBEEF
    mov     edx, 0xFFFFC000
    xor     ecx, ecx
    call    pci_bar_span
    mov     ecx, 0xFEBF0000
    cmp     rax, rcx
    jne     fail_bar
    cmp     rdx, 0x4000
    jne     fail_bar
    ret

; A device that decodes only 48 address bits leaves the top mask bits clear.
test_it_sizes_from_the_lowest_writable_bit:
    mov     edi, 0x80000004
    mov     esi, 0x00000040
    mov     edx, 0xFFFF0004
    mov     ecx, 0x0000FFFF
    call    pci_bar_span
    mov     rcx, 0x0000004080000000
    cmp     rax, rcx
    jne     fail_bar
    cmp     rdx, 0x10000
    jne     fail_bar
    ret

test_it_rejects_io_space:
    mov     edi, 0x0000E001
    xor     esi, esi
    mov     edx, 0xFFFFFF01
    xor     ecx, ecx
    call    pci_bar_span
    jmp     expect_no_span

test_it_rejects_an_unprogrammed_bar:
    mov     edi, 0x00000004
    xor     esi, esi
    mov     edx, 0xFFFF0004
    mov     ecx, 0xFFFFFFFF
    call    pci_bar_span
    jmp     expect_no_span

; 32 MiB is more than the uncacheable mapper publishes for one device.
test_it_rejects_a_window_the_mapper_cannot_take:
    mov     edi, 0xE0000000
    xor     esi, esi
    mov     edx, 0xFE000000
    xor     ecx, ecx
    call    pci_bar_span
    jmp     expect_no_span

test_it_rejects_a_base_that_is_not_size_aligned:
    mov     edi, 0xFEBF8000
    xor     esi, esi
    mov     edx, 0xFFFF0000
    xor     ecx, ecx
    call    pci_bar_span
    jmp     expect_no_span

test_it_tells_wide_bars_apart:
    mov     edi, 0x3D1C0004
    call    pci_bar_is_wide
    cmp     eax, 1
    jne     fail_bar
    mov     edi, 0xFEBF0000
    call    pci_bar_is_wide
    test    eax, eax
    jnz     fail_bar
    mov     edi, 0x0000E001
    call    pci_bar_is_wide
    test    eax, eax
    jnz     fail_bar
    ret

expect_no_span:
    test    rax, rax
    jnz     fail_bar
    test    rdx, rdx
    jnz     fail_bar
    ret

fail_bar:
    lea     rsi, [rel m_bar]
    mov     edx, m_bar_len
    jmp     host_test_fail

section .rodata
m_bar: db "pci bar span", 10
m_bar_len equ $ - m_bar
