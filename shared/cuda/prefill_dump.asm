; prefill_dump.asm — Copy one prefill residual slice to a host file.
; The file is a 32-byte header followed by n_tokens * row_floats FP32 values.
; Tag selects the path: 0 serial split, 1 serial final, 2/4 window splits,
; 3/5 window finals. g_pf_dump stays clear unless the CLI asks for the files.

bits 64
default rel

%include "constants.inc"

extern cuda_dtoh
extern sys_mmap_anon
extern sys_munmap
extern sys_openat_wr
extern sys_close
extern sys_write_all
extern sys_exit_group
extern str_len
extern g_cfg_hc_d
extern g_pf_start_pos
extern split_layer

%define DUMP_MAGIC 0x31524650
%define DUMP_HEADER 32

section .bss
alignb 8
global g_pf_dump
g_pf_dump:      resb 1
alignb 4
global g_pf_seen_lin
global g_pf_seen_full
g_pf_seen_lin:  resd 1
g_pf_seen_full: resd 1

section .rodata
dump_mmap:      db "prefill dump: mmap failed", 10, 0
dump_open:      db "prefill dump: open failed", 10, 0
dump_write:     db "prefill dump: write failed", 10, 0
path_serial_split: db "/tmp/pf-serial-split.bin", 0
path_serial_final: db "/tmp/pf-serial-final.bin", 0
path_win0_split:   db "/tmp/pf-win0-split.bin", 0
path_win0_final:   db "/tmp/pf-win0-final.bin", 0
path_win1_split:   db "/tmp/pf-win1-split.bin", 0
path_win1_final:   db "/tmp/pf-win1-final.bin", 0
paths:
    dq path_serial_split
    dq path_serial_final
    dq path_win0_split
    dq path_win0_final
    dq path_win1_split
    dq path_win1_final

section .text
global prefill_dump_residual

; void prefill_dump_residual(void *device, uint32 n_tokens, uint32 tag)
; device points at the first token to save. The stream that produced it
; must already be synchronized.
prefill_dump_residual:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13d, esi
    mov     r14d, edx
    test    r13d, r13d
    jz      .out
    cmp     r14d, 5
    ja      .out
    mov     eax, [rel g_cfg_hc_d]
    test    eax, eax
    jz      .out
    imul    eax, r13d
    shl     rax, 2
    mov     r15, rax
    lea     rdi, [rax + DUMP_HEADER]
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .mmap_fail
    mov     rbx, rax
    mov     dword [rbx], DUMP_MAGIC
    mov     [rbx + 4], r14d
    mov     [rbx + 8], r13d
    mov     eax, [rel g_cfg_hc_d]
    mov     [rbx + 12], eax
    mov     eax, [rel split_layer]
    mov     [rbx + 16], eax
    mov     eax, [rel g_pf_start_pos]
    mov     [rbx + 20], eax
    mov     eax, [rel g_pf_seen_lin]
    mov     [rbx + 24], eax
    mov     eax, [rel g_pf_seen_full]
    mov     [rbx + 28], eax
    lea     rdi, [rbx + DUMP_HEADER]
    mov     rsi, r12
    mov     rdx, r15
    call    cuda_dtoh
    mov     eax, r14d
    lea     r10, [rel paths]
    mov     rdi, [r10 + rax*8]
    call    sys_openat_wr
    cmp     rax, 0
    jl      .open_fail
    mov     r12, rax
    mov     edi, eax
    mov     rsi, rbx
    lea     rdx, [r15 + DUMP_HEADER]
    call    sys_write_all
    test    rax, rax
    jnz     .write_fail
    mov     rdi, r12
    call    sys_close
    mov     rdi, rbx
    lea     rsi, [r15 + DUMP_HEADER]
    call    sys_munmap
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.mmap_fail:
    lea     rdi, [rel dump_mmap]
    jmp     .die
.open_fail:
    mov     rdi, rbx
    lea     rsi, [r15 + DUMP_HEADER]
    call    sys_munmap
    lea     rdi, [rel dump_open]
    jmp     .die
.write_fail:
    mov     rdi, r12
    call    sys_close
    mov     rdi, rbx
    lea     rsi, [r15 + DUMP_HEADER]
    call    sys_munmap
    lea     rdi, [rel dump_write]
.die:
    mov     r12, rdi
    call    str_len
    mov     edx, eax
    mov     edi, 2
    mov     rsi, r12
    call    sys_write_all
    mov     edi, 1
    call    sys_exit_group
