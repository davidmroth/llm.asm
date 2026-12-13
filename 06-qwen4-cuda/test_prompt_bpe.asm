; Compare every token against the shared encoder using the real model table.
bits 64
default rel
%include "constants.inc"
%include "qwen4_format.inc"
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_exit_group, tok_encode_bpe
global g_ctx, _start
%define PROMPT_BYTES 16384
%include "prompt_bpe.inc"

section .bss
g_ctx: resb CTX_SIZE
statbuf: resb STAT_SIZE
reference: resd PROMPT_BYTES
actual: resd PROMPT_BYTES
text: resb PROMPT_BYTES

section .rodata
pattern: db "aaaaa lake lake lake",10,"123456789",0xc3,0xa9
pattern_size equ $ - pattern
sizes: dd 511, 512, 513, 1023, 4096, PROMPT_BYTES, 0

section .text
_start:
    cmp qword [rsp], 2
    jne .fail
    mov rdi, [rsp+16]
    call sys_openat_ro
    test rax, rax
    js .fail
    mov rbx, rax
    mov rdi, rax
    lea rsi, [statbuf]
    call sys_fstat
    test rax, rax
    jnz .fail
    mov rdi, [statbuf + STAT_ST_SIZE]
    mov rsi, rbx
    call sys_mmap_file
    test rax, rax
    js .fail
    cmp dword [rax + Q4H_MAGIC], Q4_MAGIC
    jne .fail
    mov edx, [rax + Q4H_HT_MASK]
    mov [g_ctx + CTX_HT_MASK], rdx
    add rax, [rax + Q4H_OFF_TOKENIZER]
    mov rdx, rax
    add rdx, [rax + TOKH_OFF_B2T]
    mov [g_ctx + CTX_B2T_PTR], rdx
    add rax, [rax + TOKH_OFF_HT]
    mov [g_ctx + CTX_HT_PTR], rax
    lea rdi, [text]
    mov ebx, PROMPT_BYTES / pattern_size
.fill:
    lea rsi, [pattern]
    mov ecx, pattern_size
    rep movsb
    dec ebx
    jnz .fill
    lea r12, [sizes]
.case:
    mov esi, [r12]
    test esi, esi
    jz .pass
    lea rdi, [text]
    lea rdx, [reference]
    mov ecx, PROMPT_BYTES
    call tok_encode_bpe
    mov rbx, rax
    lea rdi, [text]
    mov esi, [r12]
    lea rdx, [actual]
    mov ecx, PROMPT_BYTES
    call encode_prompt
    cmp rax, rbx
    jne .fail
    mov rcx, rax
    lea rdi, [reference]
    lea rsi, [actual]
    repe cmpsd
    jne .fail
    add r12, 4
    jmp .case
.fail:
    mov edi, 1
    call sys_exit_group
.pass:
    xor edi, edi
    call sys_exit_group
