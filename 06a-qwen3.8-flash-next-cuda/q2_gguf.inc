; Flash Next GGUF v3 first shard: 48 layers of gate, up and down Q2_0 planes.
; Only the directory is parsed on CPU. The original 18-byte blocks go to VRAM.
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_munmap, sys_close, cuda_htod
global g_q2_path, g_q2_device

section .rodata
q2_invalid: db "[ERR] Expected Flash Next Q2_0 GGUF v3 shard 1 (48 x 512 routed experts) and matching base model", 10, 0
q2_open_error: db "[ERR] Cannot open or map Q2_0 GGUF", 10, 0
q2_unmap_error: db "[ERR] Cannot release Q2_0 GGUF mapping", 10, 0
q2_arch_key: db "general.architecture"
q2_align_key: db "general.alignment"
q2_widths: db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
q2_gate: db ".ffn_gate_exps.weight"
q2_down: db ".ffn_down_exps.weight"
q2_up:   db ".ffn_up_exps.weight"
section .bss
alignb 8
g_q2_path: resq 1
g_q2_device: resq 2
q2_file: resq 1
q2_size: resq 1
q2_planes: resq Q2_LAYERS * 3
q2_stat: resb STAT_SIZE

section .text
; rsi = cursor, rdx = end. Validate the range before advancing.
%macro Q2_TAKE 1
    mov     rax, rdx
    sub     rax, rsi
    cmp     rax, %1
    jb      .bad
    add     rsi, %1
%endmacro

q2_load:
    push    rbx
    push    r12
    push    r13
    cmp     dword [rel g_cfg_nlayers], Q2_LAYERS
    jne     .bad
    cmp     dword [rel g_cfg_nexp], Q2_EXPERTS
    jne     .bad
    cmp     dword [rel g_cfg_hidden], 2560
    jne     .bad
    cmp     dword [rel g_cfg_moe_inter], 640
    jne     .bad
    cmp     dword [rel g_cfg_topk], 10
    jne     .bad
    cmp     dword [rel g_cfg_flags], Q4F_HOST_EXPERTS
    jne     .bad
    mov     ebx, 1
    cmp     qword [rel q2_file], 0
    jne     .upload
    xor     ebx, ebx
    mov     rdi, [rel g_q2_path]
    call    sys_openat_ro
    test    rax, rax
    js      .io
    mov     r12, rax
    mov     rdi, rax
    lea     rsi, [rel q2_stat]
    call    sys_fstat
    test    rax, rax
    js      .io
    mov     rdi, [rel q2_stat + STAT_ST_SIZE]
    mov     rax, Q2_DEVICE_BYTES * 2
    cmp     rdi, rax
    jb      .bad
    mov     [rel q2_size], rdi
    mov     rsi, r12
    call    sys_mmap_file
    test    rax, rax
    js      .io
    mov     [rel q2_file], rax
    mov     rdi, r12
    call    sys_close
    mov     rsi, [rel q2_file]
    mov     rdx, [rel q2_size]
    add     rdx, rsi
    cmp     dword [rsi], 'GGUF'
    jne     .bad
    cmp     dword [rsi+4], 3
    jne     .bad
    mov     r12, [rsi+8]
    mov     r13, [rsi+16]
    add     rsi, 24
    mov     r11d, 32
    xor     r9d, r9d
.metadata:
    test    r13, r13
    jz      .directory
    dec     r13
    Q2_TAKE 8
    mov     rcx, [rsi-8]
    mov     rdi, rsi
    Q2_TAKE rcx
    Q2_TAKE 4
    mov     r8d, [rsi-4]
    cmp     rcx, 20
    jne     .alignment
    mov     r10, rsi
    lea     rsi, [rel q2_arch_key]
    repe cmpsb
    mov     rsi, r10
    jne     .value
    cmp     r8d, 8
    jne     .bad
    Q2_TAKE 16
    cmp     qword [rsi-16], 8
    jne     .bad
    mov     rax, 'qwen4exp'
    cmp     [rsi-8], rax
    jne     .bad
    mov     r9d, 1
    jmp     .metadata
.alignment:
    cmp     rcx, 17
    jne     .value
    mov     r10, rsi
    lea     rsi, [rel q2_align_key]
    repe cmpsb
    mov     rsi, r10
    jne     .value
    cmp     r8d, 4
    jne     .bad
    Q2_TAKE 4
    mov     r11d, [rsi-4]
    test    r11d, r11d
    jz      .bad
    lea     eax, [r11-1]
    test    eax, r11d
    jnz     .bad
    jmp     .metadata
.value:
    mov     ecx, 1
    cmp     r8d, 9
    jne     .elements
    Q2_TAKE 12
    mov     r8d, [rsi-12]
    mov     rcx, [rsi-8]
    cmp     rcx, 0x7fffffff
    ja      .bad
.elements:
    cmp     r8d, 8
    je      .strings
    cmp     r8d, 12
    ja      .bad
    lea     rdi, [rel q2_widths]
    movzx   eax, byte [rdi+r8]
    test    eax, eax
    jz      .bad
    imul    rcx, rax
    Q2_TAKE rcx
    jmp     .metadata
.strings:
    test    rcx, rcx
    jz      .metadata
    Q2_TAKE 8
    mov     r8, [rsi-8]
    Q2_TAKE r8
    dec     rcx
    jmp     .strings

.directory:
    test    r9d, r9d
    jz      .bad
.tensor:
    test    r12, r12
    jz      .data
    dec     r12
    Q2_TAKE 8
    mov     rcx, [rsi-8]
    mov     rdi, rsi
    Q2_TAKE rcx
    mov     r9, rsi
    Q2_TAKE 4
    mov     r8d, [rsi-4]
    cmp     r8d, 4
    ja      .bad
    lea     r10, [r8*8+12]
    Q2_TAKE r10
    cmp     r8d, 3
    jne     .tensor
    cmp     rcx, 24
    jb      .tensor
    cmp     rcx, 27
    ja      .tensor
    cmp     dword [rdi], 'blk.'
    jne     .tensor
    add     rdi, 4
    cmp     byte [rdi], '0'
    jb      .tensor
    cmp     byte [rdi], '9'
    ja      .tensor
    xor     r8d, r8d
.digits:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .suffix
    imul    r8d, 10
    add     r8d, eax
    cmp     r8d, Q2_LAYERS
    jae     .tensor
    inc     rdi
    cmp     rdi, r9
    jb      .digits
    jmp     .tensor
.suffix:
    sub     r9, rdi
    lea     r8, [r8+r8*2]
    mov     r10, rsi
    mov     rcx, r9
    cmp     ecx, 19
    je      .up
    cmp     ecx, 21
    jne     .tensor
    lea     rsi, [rel q2_gate]
    cmp     byte [rdi+5], 'g'
    je      .compare
    lea     rsi, [rel q2_down]
    add     r8d, 2
    jmp     .compare
.up:
    lea     rsi, [rel q2_up]
    inc     r8d
.compare:
    repe cmpsb
    mov     rsi, r10
    jne     .tensor
    cmp     dword [rsi-12], 42
    jne     .bad
    cmp     qword [rsi-20], Q2_EXPERTS
    jne     .bad
    mov     eax, 2560
    mov     ecx, 640
    cmp     byte [rdi-16], 'd'
    jne     .dims
    xchg    eax, ecx
.dims:
    cmp     [rsi-36], rax
    jne     .bad
    cmp     [rsi-28], rcx
    jne     .bad
    lea     rdi, [rel q2_planes]
    cmp     qword [rdi+r8*8], 0
    jne     .bad
    mov     rax, [rsi-8]
    inc     rax
    mov     [rdi+r8*8], rax
    jmp     .tensor
.data:
    mov     rax, [rel q2_file]
    sub     rsi, rax
    lea     rsi, [rsi+r11-1]
    neg     r11
    and     rsi, r11
    add     rsi, rax
    sub     rdx, Q2_PLANE_BYTES
    cmp     rsi, rdx
    ja      .bad
    sub     rdx, rsi
    lea     rdi, [rel q2_planes]
    mov     ecx, Q2_LAYERS * 3
.validate:
    mov     rax, [rdi]
    dec     rax
    cmp     rax, rdx
    ja      .bad
    add     rax, rsi
    mov     [rdi], rax
    add     rdi, 8
    dec     ecx
    jnz     .validate
.upload:
    mov     rdi, Q2_DEVICE_BYTES
    call    cuda_alloc
    lea     rdi, [rel g_q2_device]
    mov     [rdi+rbx*8], rax
    mov     r12, rax
    imul    ebx, Q2_LAYERS * 3 / 2
    mov     r13d, Q2_LAYERS * 3 / 2
.plane:
    lea     rsi, [rel q2_planes]
    mov     rsi, [rsi+rbx*8]
    mov     rdi, r12
    mov     edx, Q2_PLANE_BYTES
    call    cuda_htod
    add     r12, Q2_PLANE_BYTES
    inc     ebx
    dec     r13d
    jnz     .plane
    cmp     ebx, Q2_LAYERS * 3
    jne     .scratch
    mov     rdi, [rel q2_file]
    mov     rsi, [rel q2_size]
    call    sys_munmap
    lea     rsi, [rel q2_unmap_error]
    test    rax, rax
    js      .error
    mov     qword [rel q2_file], 0
.scratch:
    ; Split nibble and FP16 scale buffers for one layer, reused in stream order.
    mov     edi, Q2_LAYER_BYTES * 2
    call    cuda_alloc
    mov     [rel g_d_cache_gu_wq], rax
    add     rax, Q2_BLOCKS * Q2_EXPERTS * 32 * 2
    mov     [rel g_d_cache_dn_wq], rax
    add     rax, Q2_BLOCKS * Q2_EXPERTS * 32
    mov     [rel g_d_cache_gu_ws], rax
    add     rax, Q2_BLOCKS * Q2_EXPERTS * 4 * 2
    mov     [rel g_d_cache_dn_ws], rax
    pop     r13
    pop     r12
    pop     rbx
    ret
.io:
    lea     rsi, [rel q2_open_error]
    jmp     .error
.bad:
    lea     rsi, [rel q2_invalid]
.error:
    mov     edi, 2
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
