; unsigned oracle_replay(tokens, prompt_len, input_count, width, predictions)
; Width zero is the serial control. Teacher forcing keeps every round on the
; recorded prefix even after a mismatch, so later errors are measurable.
global oracle_replay
oracle_replay:
    cmp     ecx, 9               ; current input plus at most eight guesses
    ja      .invalid
    test    edx, edx
    jz      .invalid
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15d, ecx
    mov     rbp, r8
    xor     ebx, ebx
.next:
    lea     rdi, [r12 + rbx*4]
    lea     esi, [r13 + rbx]
    test    r15d, r15d
    jnz     .batch
    mov     edi, [rdi]
    mov     edx, 1
    call    engine_forward_token
    mov     [rbp + rbx*4], eax
    inc     ebx
    jmp     .advance
.batch:
    mov     edx, r14d
    sub     edx, ebx
    cmp     edx, r15d
    cmova   edx, r15d
    mov     [rsp], edx
    lea     rcx, [rbp + rbx*4]
    call    engine_verify_chunk
    cmp     eax, [rsp]
    jne     .failed
    add     ebx, eax
.advance:
    cmp     ebx, r14d
    jb      .next
    mov     eax, ebx
    jmp     .return
.failed:
    xor     eax, eax
.return:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.invalid:
    xor     eax, eax
    ret
