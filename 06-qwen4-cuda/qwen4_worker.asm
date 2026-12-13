; Linux worker v2. Framed binary stdin/stdout, no HTTP or conversation policy.
bits 64
default rel
%include "constants.inc"
%define PROMPT_BYTES (4 * 1024 * 1024)
extern g_ctx, g_cfg_eos, g_cfg_vocab, g_cfg_max_seq, g_pf_capacity
extern qwen4_init, qwen4_reset, qwen4_prefix, qwen4_prefill_chunk, qwen4_forward_token
extern tok_encode_bpe, sys_write_all, sys_exit_group
%include "prompt_bpe.inc"

section .bss
word_buf: resd 1
limit: resd 1
text: resb PROMPT_BYTES
tokens: resd PROMPT_BYTES
saved_tokens: resd 524288
saved_len: resd 1
boundary: resd 1
discovery: resb 1

section .text
global _start
_start:
    cmp     qword [rsp], 4
    jne     .normal
    mov     rax, [rsp+32]
    cmp     dword [rax], 'Q4D1'
    jne     fail
    mov     byte [discovery], 1
    jmp     .init
.normal:
    cmp     qword [rsp], 3
    jne     fail
.init:
    mov     rdi, [rsp+16]
    mov     rsi, [rsp+24]
    mov     edx, 524288
    call    qwen4_init
    mov     eax, 'Q4W2'
    cmp     byte [discovery], 0
    je      .version
    mov     eax, 'Q4D1'
.version:
    call    send_word
    mov     eax, [g_cfg_max_seq]
    call    send_word
.request:
    call    read_word
    mov     [limit], eax
    xor     r12d, r12d
    xor     r15d, r15d
.segment:
    call    read_word
    test    eax, eax
    jz      .encoded
    js      .control
    add     r15, rax
    cmp     r15, PROMPT_BYTES
    ja      fail
    mov     ebx, eax
    mov     edx, eax
    lea     rsi, [text]
    call    read_exact
    lea     rdi, [text]
    mov     esi, ebx
    lea     rdx, [tokens + r12*4]
    mov     ecx, ebx
    call    encode_prompt
    add     r12, rax
    jmp     .segment
.control:
    inc     r15
    cmp     r15, PROMPT_BYTES
    ja      fail
    and     eax, 0x7fffffff
    cmp     eax, [g_cfg_vocab]
    jae     fail
    mov     [tokens + r12*4], eax
    inc     r12
    jmp     .segment
.encoded:
    test    r12, r12
    jz      .stop
    mov     eax, [limit]
    and     eax, 0x7fffffff
    add     rax, r12
    mov     ecx, [g_cfg_max_seq]
    cmp     rax, rcx
    ja      .stop
    mov     eax, r12d
    call    send_word
    ; Leave a small, mutable generation suffix and align to complete
    ; attention groups. Never restore a partial recurrent checkpoint.
    xor     eax, eax
    btr     dword [limit], 31
    jc      .boundary
    cmp     r12, 264
    jb      .boundary
    lea     eax, [r12-8]
    and     eax, -256
.boundary:
    mov     [boundary], eax
    mov     r14d, [saved_len]
    test    r14, r14
    jz      .miss
    cmp     r14d, eax
    ja      .miss
    mov     rcx, r14
    lea     rsi, [tokens]
    lea     rdi, [saved_tokens]
    repe cmpsd
    jne     .miss
    mov     edi, 1
    call    qwen4_prefix
    jmp     .ready
.miss:
    xor     r14d, r14d
    mov     [saved_len], r14d
    call    qwen4_reset
.ready:
    mov     eax, r14d
    call    send_word
    cmp     byte [discovery], 0
    je      .generate
    mov     edi, 1
    lea     rsi, [tokens]
    lea     rdx, [r12*4]
    call    sys_write_all
    test    rax, rax
    jnz     fail
.generate:
    dec     r12
    mov     ebx, [tokens + r12*4]
.step:
    ; The client grants one chunk or token at a time. Zero cancels.
    call    read_word
    test    eax, eax
    jz      .request
    cmp     eax, 1
    jne     fail
    cmp     r14, r12
    jae     .decode
    mov     r13, r12
    sub     r13, r14
    cmp     r13, [g_pf_capacity]
    cmova   r13, [g_pf_capacity]
    mov     eax, [boundary]
    sub     rax, r14
    jbe     .prefill
    cmp     r13, rax
    cmova   r13, rax
.prefill:
    lea     rdi, [tokens + r14*4]
    mov     esi, r14d
    mov     edx, r13d
    call    qwen4_prefill_chunk
    add     r14, r13
    cmp     r14d, [boundary]
    jne     .progress
    xor     edi, edi
    call    qwen4_prefix
    mov     rcx, r14
    lea     rsi, [tokens]
    lea     rdi, [saved_tokens]
    rep movsd
    mov     [saved_len], r14d
.progress:
    mov     eax, -1
    call    send_word
    jmp     .step
.decode:
    cmp     dword [limit], 0
    je      fail
    dec     dword [limit]
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    qwen4_forward_token
    inc     r14
    cmp     eax, 248044
    je      .stop
    cmp     eax, 248046
    je      .stop
    cmp     eax, [g_cfg_eos]
    je      .stop
    cmp     eax, [g_cfg_vocab]
    jae     fail
    mov     ebx, eax
    mov     rcx, [g_ctx + CTX_TOK_OFFS_PTR]
    mov     r13d, [rcx + rbx*4]
    mov     eax, [rcx + rbx*4 + 4]
    sub     eax, r13d
    mov     r15d, eax
    inc     eax
    call    send_word
    mov     edi, 1
    mov     rsi, [g_ctx + CTX_TOK_BYTES_PTR]
    add     rsi, r13
    mov     rdx, r15
    call    sys_write_all
    test    rax, rax
    jnz     fail
    jmp     .step
.stop:
    xor     eax, eax
    call    send_word
    jmp     .request

send_word:
    mov     [word_buf], eax
    mov     edi, 1
    lea     rsi, [word_buf]
    mov     edx, 4
    sub     rsp, 8
    call    sys_write_all
    add     rsp, 8
    test    rax, rax
    jnz     fail
    ret

read_word:
    lea     rsi, [word_buf]
    mov     edx, 4
    call    read_exact
    mov     eax, [word_buf]
    ret
read_exact:
    xor     edi, edi
    mov     eax, SYS_read
    syscall
    cmp     rax, -4
    je      read_exact
    test    rax, rax
    js      fail
    jz      closed
    add     rsi, rax
    sub     rdx, rax
    jnz     read_exact
    ret
closed:
    xor     edi, edi
    jmp     sys_exit_group
fail:
    mov     edi, 1
    jmp     sys_exit_group
