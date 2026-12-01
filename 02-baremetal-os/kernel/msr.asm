; Guarded model-specific register read.
;
; Reading an MSR the CPU does not implement raises #GP. The #GP stub in
; boot/boot.asm recognises a fault at msr_read_insn and resumes at
; msr_read_fault, so an optional counter can be probed without a panic.

bits 64
default rel

section .text

global msr_try_read
global msr_read_insn
global msr_read_fault

; edi = MSR number.
; rax = value and edx = 1 when the MSR exists; rax = 0 and edx = 0 otherwise.
msr_try_read:
    mov     ecx, edi
msr_read_insn:
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    mov     edx, 1
    ret
msr_read_fault:
    xor     eax, eax
    xor     edx, edx
    ret
