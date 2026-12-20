; prefill_split.asm — Decide whether one prefill chunk becomes two token windows.
; Both windows must be at least 32 tokens so DeltaNet's fast path still applies.
; The cut is a multiple of 32 so the chunked DeltaNet groups match one serial pass,
; and neither window may exceed the handoff slot.

bits 64
default rel

section .text
global prefill_split_chunk

; int prefill_split_chunk(uint32 B, uint32 start, Window *out, uint32 slot)
; Window is {u32 b, u32 start} twice. slot is the handoff capacity in tokens
; (0 means no extra cap). Returns 1 when the split is usable.
prefill_split_chunk:
    cmp     edi, 64
    jb      .no
    mov     eax, edi
    shr     eax, 1
    add     eax, 31
    and     eax, ~31
    mov     r8d, edi
    sub     r8d, 32
    cmp     eax, r8d
    jbe     .sized
    mov     eax, r8d
    and     eax, ~31
.sized:
    cmp     eax, 32
    jb      .no
    test    ecx, ecx
    jz      .uncapped
    cmp     eax, ecx
    jbe     .first_fits
    mov     eax, ecx
    and     eax, ~31
    cmp     eax, 32
    jb      .no
.first_fits:
.uncapped:
    mov     r9d, edi
    sub     r9d, eax
    cmp     r9d, 32
    jb      .no
    test    ecx, ecx
    jz      .write
    cmp     r9d, ecx
    ja      .no
.write:
    mov     ecx, r9d
    mov     r8d, esi
    mov     [rdx], eax
    mov     [rdx + 4], r8d
    mov     [rdx + 8], ecx
    add     r8d, eax
    mov     [rdx + 12], r8d
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret
