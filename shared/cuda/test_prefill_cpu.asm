; test_prefill_cpu.asm — Q4 gemv, SiLU, window split, and rare-miss partition.
; Exit 0 when every case matches. A failing case writes its name to stderr.

bits 64
default rel

%include "expert_partition.inc"

section .data
align 32
xones:      times 32 dd 1.0
wq88:       times 16 db 0x88
wq99:       times 16 db 0x99
wq21:       times 16 db 0x21
ws1:        dw 0x3c00
silu_lo:    dd 0.7310
silu_hi:    dd 0.7312
m_zero:     db "gemv zero", 10
m_zero_n    equ $ - m_zero
m_one:      db "gemv ones", 10
m_one_n     equ $ - m_one
m_nib:      db "gemv nibbles", 10
m_nib_n     equ $ - m_nib
m_silu0:    db "silu zero", 10
m_silu0_n   equ $ - m_silu0
m_silu1:    db "silu one", 10
m_silu1_n   equ $ - m_silu1
m_split:    db "split", 10
m_split_n   equ $ - m_split
m_part:     db "partition", 10
m_part_n    equ $ - m_part
m_rank:     db "rank", 10
m_rank_n    equ $ - m_rank
m_batch:    db "batch", 10
m_batch_n   equ $ - m_batch
m_share:    db "share", 10
m_share_n   equ $ - m_share
xzero:      times 32 dd 0.0

section .bss
alignb 32
y:          resd 4
gemm_y:     resd 2
win:        resb 16
tasks:      resb 80
gpu_buf:    resb 80
rare_buf:   resb 80
keys:       resd 16
part:       resb PART_SIZE
heat:       resd 4
admit:      resb 4
rank:       resb 24

section .text
extern q4_gemv
extern q4_gemm_n
extern expert_silu
extern prefill_split_chunk
extern expert_partition
extern expert_rank_admit

global _start
_start:
    and     rsp, -16
    call    test_gemv
    call    test_batch
    call    test_silu
    call    test_split
    call    test_partition
    call    test_share
    call    test_rank
    mov     eax, 60
    xor     edi, edi
    syscall

test_gemv:
    lea     rdi, [rel wq88]
    lea     rsi, [rel ws1]
    lea     rdx, [rel xones]
    lea     rcx, [rel y]
    mov     r8d, 1
    mov     r9d, 32
    call    q4_gemv
    cmp     dword [rel y], 0
    je      .ones
    lea     rsi, [rel m_zero]
    mov     edx, m_zero_n
    jmp     fail
.ones:
    lea     rdi, [rel wq99]
    lea     rsi, [rel ws1]
    lea     rdx, [rel xones]
    lea     rcx, [rel y]
    mov     r8d, 1
    mov     r9d, 32
    call    q4_gemv
    mov     eax, [rel y]
    mov     ecx, 0x42000000
    cmp     eax, ecx
    je      .nib
    lea     rsi, [rel m_one]
    mov     edx, m_one_n
    jmp     fail
.nib:
    lea     rdi, [rel wq21]
    lea     rsi, [rel ws1]
    lea     rdx, [rel xones]
    lea     rcx, [rel y]
    mov     r8d, 1
    mov     r9d, 32
    call    q4_gemv
    mov     eax, [rel y]
    mov     ecx, 0xc3500000
    cmp     eax, ecx
    je      .ok
    lea     rsi, [rel m_nib]
    mov     edx, m_nib_n
    jmp     fail
.ok:
    ret

test_batch:
    sub     rsp, 32
    lea     rax, [rel xones]
    mov     [rsp], rax
    lea     rax, [rel xzero]
    mov     [rsp + 8], rax
    lea     rax, [rel gemm_y]
    mov     [rsp + 16], rax
    lea     rax, [rel gemm_y + 4]
    mov     [rsp + 24], rax
    lea     rdi, [rel wq99]
    lea     rsi, [rel ws1]
    mov     rdx, rsp
    lea     rcx, [rsp + 16]
    mov     r8d, 1
    mov     r9d, 32
    mov     r10d, 2
    call    q4_gemm_n
    mov     eax, [rel gemm_y]
    mov     ecx, 0x42000000
    cmp     eax, ecx
    jne     .bad
    cmp     dword [rel gemm_y + 4], 0
    jne     .bad
    lea     rax, [rel xones]
    mov     [rsp], rax
    lea     rax, [rel gemm_y]
    mov     [rsp + 16], rax
    lea     rdi, [rel wq99]
    lea     rsi, [rel ws1]
    mov     rdx, rsp
    lea     rcx, [rsp + 16]
    mov     r8d, 1
    mov     r9d, 32
    mov     r10d, 1
    call    q4_gemm_n
    mov     eax, [rel gemm_y]
    mov     ecx, 0x42000000
    cmp     eax, ecx
    jne     .bad
    add     rsp, 32
    ret
.bad:
    add     rsp, 32
    lea     rsi, [rel m_batch]
    mov     edx, m_batch_n
    jmp     fail

test_silu:
    xorps   xmm0, xmm0
    call    expert_silu
    movd    eax, xmm0
    test    eax, eax
    jz      .one
    lea     rsi, [rel m_silu0]
    mov     edx, m_silu0_n
    jmp     fail
.one:
    mov     eax, 0x3f800000
    movd    xmm0, eax
    call    expert_silu
    movss   xmm1, [rel silu_lo]
    comiss  xmm0, xmm1
    jb      .bad
    movss   xmm1, [rel silu_hi]
    comiss  xmm0, xmm1
    jbe     .ok
.bad:
    lea     rsi, [rel m_silu1]
    mov     edx, m_silu1_n
    jmp     fail
.ok:
    ret

test_split:
    mov     edi, 4096
    xor     esi, esi
    xor     ecx, ecx
    lea     rdx, [rel win]
    call    prefill_split_chunk
    cmp     eax, 1
    jne     .bad
    cmp     dword [rel win], 2048
    jne     .bad
    cmp     dword [rel win + 4], 0
    jne     .bad
    cmp     dword [rel win + 8], 2048
    jne     .bad
    cmp     dword [rel win + 12], 2048
    jne     .bad
    mov     edi, 63
    xor     esi, esi
    xor     ecx, ecx
    lea     rdx, [rel win]
    call    prefill_split_chunk
    test    eax, eax
    jnz     .bad
    mov     edi, 64
    xor     esi, esi
    xor     ecx, ecx
    lea     rdx, [rel win]
    call    prefill_split_chunk
    cmp     eax, 1
    jne     .bad
    cmp     dword [rel win], 32
    jne     .bad
    cmp     dword [rel win + 8], 32
    jne     .bad
    cmp     dword [rel win + 12], 32
    jne     .bad
    mov     edi, 100
    mov     esi, 10
    xor     ecx, ecx
    lea     rdx, [rel win]
    call    prefill_split_chunk
    cmp     eax, 1
    jne     .bad
    cmp     dword [rel win], 64
    jne     .bad
    cmp     dword [rel win + 4], 10
    jne     .bad
    cmp     dword [rel win + 8], 36
    jne     .bad
    cmp     dword [rel win + 12], 74
    jne     .bad
    mov     edi, 6144
    xor     esi, esi
    xor     ecx, ecx
    lea     rdx, [rel win]
    call    prefill_split_chunk
    cmp     eax, 1
    jne     .bad
    cmp     dword [rel win], 3072
    jne     .bad
    cmp     dword [rel win + 8], 3072
    jne     .bad
    cmp     dword [rel win + 12], 3072
    jne     .bad
    mov     edi, 4095
    xor     esi, esi
    mov     ecx, 2048
    lea     rdx, [rel win]
    call    prefill_split_chunk
    cmp     eax, 1
    jne     .bad
    cmp     dword [rel win], 2048
    jne     .bad
    cmp     dword [rel win + 8], 2047
    jne     .bad
    ret
.bad:
    lea     rsi, [rel m_split]
    mov     edx, m_split_n
    jmp     fail

; edi = cutoff. Uses the two-record fixture and checks gpu/rare counts in eax/edx.
test_partition:
    call    fill_keys
    mov     dword [rel tasks], 2
    mov     dword [rel tasks + 16], 3
    mov     dword [rel tasks + 20], 0
    mov     dword [rel tasks + 24], 2
    mov     dword [rel tasks + 32], 5
    mov     dword [rel tasks + 36], 10
    mov     dword [rel tasks + 40], 40
    mov     edi, 8
    call    run_part
    cmp     eax, 1
    jne     .bad
    cmp     edx, 1
    jne     .bad
    cmp     ecx, 2
    jne     .bad
    mov     edi, 1
    call    run_part
    cmp     eax, 2
    jne     .bad
    cmp     edx, 0
    jne     .bad
    mov     dword [rel tasks + 16], 4
    mov     dword [rel tasks + 20], 0
    mov     dword [rel tasks + 24], 40
    mov     dword [rel tasks + 32], 4
    mov     dword [rel tasks + 36], 32
    mov     dword [rel tasks + 40], 40
    mov     dword [rel keys + 4 * 4], -1
    mov     edi, 8
    call    run_part
    cmp     eax, 2
    jne     .bad
    cmp     edx, 0
    jne     .bad
    ret
.bad:
    lea     rsi, [rel m_part]
    mov     edx, m_part_n
    jmp     fail

fill_keys:
    lea     rdi, [rel keys]
    mov     eax, -1
    mov     ecx, 16
    rep     stosd
    mov     dword [rel keys + 5 * 4], 0
    ret

; edi = cutoff. eax = gpu tiles, edx = rare tiles, ecx = rare tokens.
run_part:
    lea     rax, [rel part]
    lea     rcx, [rel tasks]
    mov     [rax + PART_TASKS], rcx
    lea     rcx, [rel keys]
    mov     [rax + PART_KEYS], rcx
    lea     rcx, [rel gpu_buf]
    mov     [rax + PART_GPU], rcx
    lea     rcx, [rel rare_buf]
    mov     [rax + PART_RARE], rcx
    mov     dword [rax + PART_NTILES], 2
    mov     dword [rax + PART_LAYER], 0
    mov     dword [rax + PART_NEXP], 8
    mov     [rax + PART_CUTOFF], edi
    mov     dword [rax + PART_CAP], 1024
    mov     qword [rax + PART_ADMIT], 0
    mov     dword [rax + PART_SHARE], 0
    mov     rdi, rax
    call    expert_partition
    mov     eax, [rel part + PART_GPU_N]
    mov     edx, [rel part + PART_RARE_N]
    mov     ecx, [rel part + PART_RARE_TOK]
    ret

test_share:
    lea     rdi, [rel keys]
    mov     eax, -1
    mov     ecx, 16
    rep     stosd
    mov     dword [rel admit], 0
    mov     dword [rel tasks], 2
    mov     dword [rel tasks + 16], 1
    mov     dword [rel tasks + 20], 0
    mov     dword [rel tasks + 24], 2
    mov     dword [rel tasks + 32], 2
    mov     dword [rel tasks + 36], 0
    mov     dword [rel tasks + 40], 40
    mov     edi, 33
    mov     esi, 1
    call    run_share
    cmp     eax, 1
    jne     .bad
    cmp     edx, 1
    jne     .bad
    cmp     ecx, 2
    jne     .bad
    mov     edi, 33
    xor     esi, esi
    call    run_share
    cmp     eax, 0
    jne     .bad
    cmp     edx, 2
    jne     .bad
    cmp     ecx, 42
    jne     .bad
    mov     byte [rel admit + 1], 1
    mov     edi, 33
    mov     esi, 1
    call    run_share
    cmp     eax, 2
    jne     .bad
    cmp     edx, 0
    jne     .bad
    mov     byte [rel admit + 1], 0
    mov     dword [rel keys + 1 * 4], 0
    mov     dword [rel tasks + 24], 2
    mov     dword [rel tasks + 40], 2
    mov     edi, 33
    mov     esi, 1
    call    run_share
    cmp     eax, 1
    jne     .bad
    cmp     edx, 1
    jne     .bad
    cmp     ecx, 2
    jne     .bad
    ret
.bad:
    lea     rsi, [rel m_share]
    mov     edx, m_share_n
    jmp     fail

; edi = cutoff, esi = share flag. eax = gpu tiles, edx = rare tiles, ecx = rare tokens.
run_share:
    lea     rax, [rel part]
    lea     rcx, [rel tasks]
    mov     [rax + PART_TASKS], rcx
    lea     rcx, [rel keys]
    mov     [rax + PART_KEYS], rcx
    lea     rcx, [rel gpu_buf]
    mov     [rax + PART_GPU], rcx
    lea     rcx, [rel rare_buf]
    mov     [rax + PART_RARE], rcx
    mov     dword [rax + PART_NTILES], 2
    mov     dword [rax + PART_LAYER], 0
    mov     dword [rax + PART_NEXP], 8
    mov     [rax + PART_CUTOFF], edi
    mov     dword [rax + PART_CAP], 1024
    lea     rcx, [rel admit]
    mov     [rax + PART_ADMIT], rcx
    mov     [rax + PART_SHARE], esi
    mov     rdi, rax
    call    expert_partition
    mov     eax, [rel part + PART_GPU_N]
    mov     edx, [rel part + PART_RARE_N]
    mov     ecx, [rel part + PART_RARE_TOK]
    ret

test_rank:
    mov     dword [rel heat], 1
    mov     dword [rel heat + 4], 50
    mov     dword [rel heat + 8], 10
    mov     dword [rel heat + 12], 5
    mov     dword [rel admit], 0
    lea     rax, [rel rank]
    lea     rcx, [rel heat]
    mov     [rax], rcx
    lea     rcx, [rel admit]
    mov     [rax + 8], rcx
    mov     dword [rax + 16], 4
    mov     dword [rax + 20], 1
    mov     rdi, rax
    call    expert_rank_admit
    cmp     byte [rel admit + 1], 1
    jne     .bad
    cmp     byte [rel admit], 0
    jne     .bad
    cmp     byte [rel admit + 2], 0
    jne     .bad
    mov     dword [rel heat], 5
    mov     dword [rel heat + 4], 5
    mov     dword [rel heat + 8], 0
    mov     dword [rel heat + 12], 0
    mov     dword [rel admit], 0
    mov     dword [rel rank + 20], 1
    lea     rdi, [rel rank]
    call    expert_rank_admit
    cmp     byte [rel admit], 1
    jne     .bad
    cmp     byte [rel admit + 1], 0
    jne     .bad
    ret
.bad:
    lea     rsi, [rel m_rank]
    mov     edx, m_rank_n
    jmp     fail

fail:
    mov     edi, 2
    mov     eax, 1
    syscall
    mov     eax, 60
    mov     edi, 1
    syscall
