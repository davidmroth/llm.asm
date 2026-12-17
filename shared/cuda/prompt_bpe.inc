; ============================================================================
; prompt_bpe.inc — Fast O(N log N) tournament-tree BPE encoder for long prompts
; Only the merged token and its left neighbour can gain new outgoing pairs.
; Requires PROMPT_BYTES, tok_encode_bpe, and g_ctx to be defined/imported.
; ============================================================================
section .bss
alignb 8
pair_tree: resq 2 * PROMPT_BYTES
pair_left: resd PROMPT_BYTES + 1
pair_right: resd PROMPT_BYTES
pair_value: resd PROMPT_BYTES

section .text
encode_prompt:
    cmp rsi, 512
    jb tok_encode_bpe
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx, rsi
    mov r15, rdx
    mov r12, [rel g_ctx + CTX_B2T_PTR]
    mov r13, [rel g_ctx + CTX_HT_PTR]
    mov r14, [rel g_ctx + CTX_HT_MASK]
    xor ecx, ecx
.map:
    movzx eax, byte [rdi + rcx]
    mov eax, [r12 + rax*4]
    mov [r15 + rcx*4], eax
    lea eax, [rcx-1]
    mov [pair_left + rcx*4], eax
    lea eax, [rcx+1]
    mov [pair_right + rcx*4], eax
    inc ecx
    cmp ecx, ebx
    jb .map
.leaves:
    dec ecx
    call .lookup
    lea edx, [rbx + rcx]
    mov [pair_tree + rdx*8], rax
    test ecx, ecx
    jnz .leaves
    mov edx, ebx
.build:
    dec edx
    call .minimum
    cmp edx, 1
    ja .build
.merge:
    mov r12, [pair_tree + 8]
    cmp r12, -1
    je .compact
    mov r12d, r12d
    mov eax, [pair_value + r12*4]
    mov [r15 + r12*4], eax
    mov ecx, [pair_right + r12*4]
    mov eax, [pair_right + rcx*4]
    mov [pair_right + r12*4], eax
    mov [pair_left + rax*4], r12d
    mov rax, -1
    call .update
    mov ecx, r12d
    call .lookup
    call .update
    mov ecx, [pair_left + r12*4]
    test ecx, ecx
    js .merge
    call .lookup
    call .update
    jmp .merge
.compact:
    xor eax, eax
    xor ecx, ecx
.copy:
    mov edx, [r15 + rcx*4]
    mov [r15 + rax*4], edx
    inc eax
    mov ecx, [pair_right + rcx*4]
    cmp ecx, ebx
    jb .copy
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.lookup:
    mov edx, [pair_right + rcx*4]
    cmp edx, ebx
    jae .missing
    mov eax, [r15 + rcx*4]
    shl rax, 32
    mov edx, [r15 + rdx*4]
    or rax, rdx
    mov rdx, FIB_MULT_64
    imul rdx, rax
    shr rdx, HT_SHIFT
.probe:
    mov r8, rdx
    shl r8, 4
    add r8, r13
    cmp dword [r8 + HT_RANK], HT_EMPTY_RANK
    je .missing
    cmp [r8 + HT_KEY], rax
    je .found
    inc rdx
    and rdx, r14
    jmp .probe
.found:
    mov eax, [r8 + HT_MERGED]
    mov [pair_value + rcx*4], eax
    mov eax, [r8 + HT_RANK]
    shl rax, 32
    or rax, rcx
    ret
.missing:
    mov rax, -1
    ret
.update:
    lea edx, [rbx + rcx]
    mov [pair_tree + rdx*8], rax
.parent:
    shr edx, 1
    call .minimum
    cmp edx, 1
    ja .parent
    ret
.minimum:
    lea eax, [rdx + rdx]
    mov r8, [pair_tree + rax*8]
    mov r9, [pair_tree + rax*8 + 8]
    cmp r8, r9
    cmova r8, r9
    mov [pair_tree + rdx*8], r8
    ret
