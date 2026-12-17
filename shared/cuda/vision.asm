; ============================================================================
; vision.asm — Persistent RGB8 -> merged FP16 vision embeddings, Linux x86-64.
; Parameterized via model.inc (MODEL_VISION_HIDDEN, MODEL_VISION_NAME).
; ============================================================================
bits 64
default rel
%include "constants.inc"
%include "cuda_driver.inc"
%include "model.inc"
extern cuda_init_device, cuda_load_ptx_mod_raw, cuda_get_fn_raw
extern cuda_alloc, cuda_free, cuda_launch, cuda_htod, cuda_dtoh
extern sys_write_all, sys_exit_group
%include "vision_weights.inc"

%ifndef MODEL_VISION_NAME
    %define MODEL_VISION_NAME "qwen4-vision"
%endif

%define MAX_PIXELS 16777216
%define PATCH 1536
%define MERGED (4*VW_HIDDEN)
%define OUTPUT MODEL_VISION_HIDDEN
%define HEAD_DIM (VW_HIDDEN/VW_HEADS)
%if VW_INTERMEDIATE < 3*VW_HIDDEN || VW_INTERMEDIATE < PATCH || VW_HIDDEN < OUTPUT/4
    %error Workspace too small
%endif

section .rodata
model_ptx: incbin "kernels/vision.ptx"
    db 0
input_ptx: incbin "kernels/vision_input.ptx"
    db 0
failure: db MODEL_VISION_NAME, ": invalid weights, image frame or I/O failure", 10
failure_len equ $-failure

section .bss
runtime: resb CU_RT_SIZE
frame: resd 2
rows: resq 1
groups: resq 1
grid_h: resq 1
grid_w: resq 1
capacity: resq 1
state: resq 1
temp: resq 1
wide: resq 1
params: resq 7
host: resb MAX_PIXELS*4

section .data
cfg: dd 1,1,1,256,1,1,0,0
     dq argptrs,0
argptrs:
%assign k 0
%rep 7
    dq params+8*k
%assign k k+1
%endrep

%macro resolve 1
    section .rodata
    %%name: db "vision_", %str(%1), 0
    section .bss
    fn_%1: resq 1
    section .text
    mov rdi, r12
    lea rsi, [%%name]
    call cuda_get_fn_raw
    mov [fn_%1], rax
%endmacro

; One-dimensional grid: [row count] * channels / elements per CTA.
; All kernel arguments are device pointers or zero-extended u32 values.
%macro launch 5-11
    mov eax, %2
    imul eax, %3
    add eax, %4-1
    shr eax, __?ilog2e?__(%4)
    mov [cfg+LAUNCH_GRID_X], eax
    mov rdi, [fn_%1]
    lea rsi, [cfg]
    %rotate 4
    %assign slot 0
    %rep %0-4
        mov rax, %1
        mov [params+slot*8], rax
        %assign slot slot+1
        %rotate 1
    %endrep
    call cuda_launch
%endmacro

%macro dense 7
    launch dense, %5, %7, 8, %1, %2, %3, %4, %5, %6, %7
%endmacro

section .text
global _start
_start:
    cmp qword [rsp], 2
    jne fail
    lea rdi, [runtime]
    xor esi, esi                 ; ordinal within CUDA_VISIBLE_DEVICES
    call cuda_init_device
    mov rdi, [rsp+16]
    call vision_weights_load
    test eax, eax
    jnz fail
    lea rdi, [model_ptx]
    call cuda_load_ptx_mod_raw
    mov r12, rax
    resolve dense
    resolve norm
    resolve add
    resolve gelu
    resolve gelu_erf
    resolve rope
    resolve attn
    lea rdi, [input_ptx]
    call cuda_load_ptx_mod_raw
    mov r12, rax
    resolve pack
    resolve pos
    resolve half

.next:
    lea rsi, [frame]
    mov edx, 8
    call read_exact
    mov eax, [frame]
    mov ecx, [frame+4]
    mov edx, eax
    or edx, ecx
    test edx, 31
    jnz fail
    mov edi, eax
    imul rdi, rcx
    test rdi, rdi
    jz fail
    cmp rdi, MAX_PIXELS
    ja fail
    shr eax, 4
    shr ecx, 4
    mov [grid_w], rax
    mov [grid_h], rcx
    lea r13, [rdi+rdi*2]
    shr edi, 8
    mov [rows], rdi
    shr edi, 2
    mov [groups], rdi
    lea rsi, [host]
    mov rdx, r13
    call read_exact

    ; Reuse one allocation. temp doubles as RGB input and FP16 output;
    ; wide holds patch vectors, then QKV, then the expanded MLP.
    mov rbx, [rows]
    cmp rbx, [capacity]
    jbe .ready
    mov rdi, [state]
    test rdi, rdi
    jz .alloc
    call cuda_free
.alloc:
    mov [capacity], rbx
    imul rdi, rbx, 4*(2*VW_HIDDEN+VW_INTERMEDIATE)
    call cuda_alloc
    mov [state], rax
    imul rcx, rbx, 4*VW_HIDDEN
    add rax, rcx
    mov [temp], rax
    add rax, rcx
    mov [wide], rax
.ready:
    mov rdi, [temp]
    lea rsi, [host]
    mov rdx, r13
    call cuda_htod
    launch pack, [rows], PATCH, 256, [wide], [temp], [grid_h], [grid_w]
    dense [state], [wide], [vw_patch_w], [vw_patch_b], [rows], PATCH, VW_HIDDEN
    launch pos, [rows], VW_HIDDEN, 256, [state], [vw_pos], [grid_h], [grid_w], VW_HIDDEN, VW_POS_SIDE

    lea r12, [vw_blocks]
    mov r13d, VW_DEPTH
    imul r14, rbx, VW_HIDDEN
    imul r15, rbx, VW_INTERMEDIATE
.block:
    launch norm, [rows], 1, 1, [temp], [state], [r12+VW_NORM1_W], [r12+VW_NORM1_B], VW_HIDDEN
    dense [wide], [temp], [r12+VW_QKV_W], [r12+VW_QKV_B], [rows], VW_HIDDEN, 3*VW_HIDDEN
    launch rope, [rows], VW_HIDDEN/2, 256, [wide], [grid_w], VW_HEADS, HEAD_DIM, [rows]
    launch attn, [rows], VW_HEADS, 1, [temp], [wide], [rows], VW_HEADS, HEAD_DIM
    dense [wide], [temp], [r12+VW_PROJ_W], [r12+VW_PROJ_B], [rows], VW_HIDDEN, VW_HIDDEN
    launch add, [rows], VW_HIDDEN, 256, [state], [wide], r14
    launch norm, [rows], 1, 1, [temp], [state], [r12+VW_NORM2_W], [r12+VW_NORM2_B], VW_HIDDEN
    dense [wide], [temp], [r12+VW_FC1_W], [r12+VW_FC1_B], [rows], VW_HIDDEN, VW_INTERMEDIATE
    launch gelu, [rows], VW_INTERMEDIATE, 256, [wide], r15
    dense [temp], [wide], [r12+VW_FC2_W], [r12+VW_FC2_B], [rows], VW_INTERMEDIATE, VW_HIDDEN
    launch add, [rows], VW_HIDDEN, 256, [state], [temp], r14
    add r12, VW_STRIDE
    dec r13d
    jnz .block

    ; Patch order already places each 2x2 group contiguously.
    launch norm, [rows], 1, 1, [temp], [state], [vw_merger_norm_w], [vw_merger_norm_b], VW_HIDDEN
    dense [wide], [temp], [vw_merger_fc1_w], [vw_merger_fc1_b], [groups], MERGED, MERGED
    launch gelu_erf, [groups], MERGED, 256, [wide], r14
    dense [state], [wide], [vw_merger_fc2_w], [vw_merger_fc2_b], [groups], MERGED, OUTPUT
    imul rbx, [groups], OUTPUT
    launch half, [groups], OUTPUT, 256, [temp], [state], rbx
    lea rdi, [host]
    mov rsi, [temp]
    lea rdx, [rbx*2]
    call cuda_dtoh
    mov edi, 1
    lea rsi, [host]
    lea rdx, [rbx*2]
    call sys_write_all
    test eax, eax
    jnz fail
    jmp .next

read_exact:
    xor edi, edi
.more:
    mov eax, SYS_read
    syscall
    cmp rax, -4
    je .more
    test rax, rax
    js fail
    jz .eof
    add rsi, rax
    sub rdx, rax
    jnz .more
    ret
.eof:
    lea rax, [frame]
    cmp rsi, rax
    jne fail
    jmp sys_exit_group

fail:
    and rsp, -16
    mov edi, 2
    lea rsi, [failure]
    mov edx, failure_len
    call sys_write_all
    mov edi, 1
    call sys_exit_group
