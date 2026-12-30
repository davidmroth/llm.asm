; prefill.asm — Public Prefill interface.
; CLI and worker call prefill_consume. Chunk size, two-chunk pairing, and
; the serial fallback stay behind this file.

bits 64
default rel

%include "cuda_driver.inc"

extern g_pf_capacity
%ifdef PREFILL_PAIR
extern engine_prefill_group
%else
extern engine_prefill_chunk
%endif

section .text

; uint32 prefill_chunk_limit_for(uint32 prompt_tokens)
; A prompt of 4,096 tokens or fewer keeps the 4,096 scratch. A longer prompt
; raises the chunk to the prompt length, capped at PF_MAX_B.
global prefill_chunk_limit_for
prefill_chunk_limit_for:
    mov     eax, edi
    cmp     eax, 4096
    jbe     .short
    cmp     eax, PF_MAX_B
    jbe     .done
    mov     eax, PF_MAX_B
    ret
.short:
    mov     eax, 4096
.done:
    ret

; uint32 prefill_max_grant(void)
; Largest token count Prefill will take in one consume.
global prefill_max_grant
prefill_max_grant:
    mov     rax, [rel g_pf_capacity]
%ifdef PREFILL_PAIR
    imul    rax, PF_WINDOWS
%endif
    ret

; uint32 prefill_consume(const uint32 *tok_ids, uint32 start_pos, uint32 available)
; Runs as many prompt tokens as the current schedule allows, up to available.
; Returns the consumed count. A zero grant or a zero capacity returns zero.
global prefill_consume
prefill_consume:
    test    edx, edx
    jz      .none
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, rdi
    mov     r13d, esi
    mov     ebx, edx
    call    prefill_max_grant
    test    eax, eax
    jz      .empty
    cmp     ebx, eax
    cmova   ebx, eax
    mov     rdi, r12
    mov     esi, r13d
    mov     edx, ebx
%ifdef PREFILL_PAIR
    call    engine_prefill_group
%else
    call    engine_prefill_chunk
    mov     eax, ebx
%endif
    jmp     .done
.empty:
    xor     eax, eax
.done:
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.none:
    xor     eax, eax
    ret
