; ============================================================================
; vision_weights.inc — FP16 Vision Sidecar Directory & Scatter Loader
; Parameterized by MODEL_VISION_HIDDEN (2048 for Qwen4, 2560 for Flash-Next).
; ============================================================================
%define VW_DEPTH 27
%define VW_HIDDEN 1152
%define VW_HEADS 16
%define VW_INTERMEDIATE 4304
%define VW_POS_SIDE 48

%ifndef MODEL_VISION_HIDDEN
    %define MODEL_VISION_HIDDEN 2048
%endif

%define VW_PROJ_B  0
%define VW_PROJ_W  8
%define VW_QKV_B   16
%define VW_QKV_W   24
%define VW_FC1_B   32
%define VW_FC1_W   40
%define VW_FC2_B   48
%define VW_FC2_W   56
%define VW_NORM1_B 64
%define VW_NORM1_W 72
%define VW_NORM2_B 80
%define VW_NORM2_W 88
%define VW_STRIDE  96

section .bss
alignb 8
vw_device: resq 1
vw_blocks: resb VW_DEPTH * VW_STRIDE
vw_merger_fc1_b: resq 1
vw_merger_fc1_w: resq 1
vw_merger_fc2_b: resq 1
vw_merger_fc2_w: resq 1
vw_merger_norm_b: resq 1
vw_merger_norm_w: resq 1
vw_patch_b: resq 1
vw_patch_w: resq 1
vw_pos: resq 1

; Generate both the expected JSON tensor directory and a scatter table
; (pointer slot, byte offset) from the same dimensions at assembly time.
%assign vw_offset 0
%macro vw_tensor 3-*
    section .data
    dd %1 - vw_blocks, vw_offset
    section .rodata
    db ', "model.visual.', %2, '": {"dtype": "F16", "shape": ['
    %defstr %%start vw_offset
    %assign %%size 2
    %rotate 2
    %rep %0 - 2
        %if %%size != 2
            db ', '
        %endif
        %assign %%dim %1
        %defstr %%digits %%dim
        db %%digits
        %assign %%size %%size * %%dim
        %rotate 1
    %endrep
    %assign vw_offset vw_offset + %%size
    %defstr %%end vw_offset
    db '], "data_offsets": [', %%start, ', ', %%end, ']}'
%endmacro

%macro vw_module 3-*
    %strcat %%bias %2, '.bias'
    %strcat %%weight %2, '.weight'
    vw_tensor %1, %%bias, %3
    vw_tensor %1 + 8, %%weight, %{3:-1}
%endmacro

section .data
align 8
vw_table:
section .rodata
vw_prefix: db '{"__metadata__": {"vision_config": "'
vw_prefix_len equ $ - vw_prefix
%macro vw_emit_blocks VW_DEPTH
    %rep %0
        %defstr vw_digits %1
        %strcat vw_name 'blocks.', vw_digits, '.'
        %define vw_slot vw_blocks + %1 * VW_STRIDE
        vw_module vw_slot + VW_PROJ_B,  %strcat(vw_name, 'attn.proj'),      VW_HIDDEN, VW_HIDDEN
        vw_module vw_slot + VW_QKV_B,   %strcat(vw_name, 'attn.qkv'),       3*VW_HIDDEN, VW_HIDDEN
        vw_module vw_slot + VW_FC1_B,   %strcat(vw_name, 'mlp.linear_fc1'), VW_INTERMEDIATE, VW_HIDDEN
        vw_module vw_slot + VW_FC2_B,   %strcat(vw_name, 'mlp.linear_fc2'), VW_HIDDEN, VW_INTERMEDIATE
        vw_module vw_slot + VW_NORM1_B, %strcat(vw_name, 'norm1'),          VW_HIDDEN
        vw_module vw_slot + VW_NORM2_B, %strcat(vw_name, 'norm2'),          VW_HIDDEN
        %rotate 1
    %endrep
%endmacro
vw_directory:
    ; Python sorted(names) orders decimal block indices lexicographically.
    vw_emit_blocks 0,1,10,11,12,13,14,15,16,17,18,19,2,20,21,22,23,24,25,26,3,4,5,6,7,8,9
    vw_module vw_merger_fc1_b, 'merger.linear_fc1', 4*VW_HIDDEN, 4*VW_HIDDEN
    vw_module vw_merger_fc2_b, 'merger.linear_fc2', MODEL_VISION_HIDDEN, 4*VW_HIDDEN
    vw_module vw_merger_norm_b, 'merger.norm', VW_HIDDEN
    vw_module vw_patch_b, 'patch_embed.proj', VW_HIDDEN, 3, 2, 16, 16
    vw_tensor vw_pos, 'pos_embed.weight', VW_POS_SIDE*VW_POS_SIDE, VW_HIDDEN
    db '}'
vw_directory_len equ $ - vw_directory
vw_bytes equ vw_offset
section .data
vw_count equ ($ - vw_table) / 8

section .text
extern cuMemAlloc_v2, cuMemcpyHtoD_v2, cuMemFree_v2

; rdi = path, CUDA context current. Returns 0 on success, -1 on failure.
vision_weights_load:
    push rbx
    push r12
    push r13
    mov eax, 2                 ; open read-only
    xor esi, esi
    syscall
    test rax, rax
    js .fail
    mov ebx, eax
    mov edi, ebx
    xor esi, esi
    mov edx, 2                 ; lseek SEEK_END
    mov eax, 8
    syscall
    mov r12, rax
    sub rax, vw_bytes
    cmp rax, 1024 * 1024
    ja .close_fail
    cmp rax, 8 + vw_prefix_len + 2 + vw_directory_len
    jb .close_fail
    test al, 63
    jnz .close_fail
    xor edi, edi
    mov rsi, r12
    mov edx, 1                 ; PROT_READ
    mov r10d, 2                ; MAP_PRIVATE
    mov r8d, ebx
    xor r9d, r9d
    mov eax, 9
    syscall
    mov r13, rax
    mov edi, ebx
    mov eax, 3
    syscall
    test r13, r13
    js .fail

    mov ebx, -1
    lea rdx, [r12 - vw_bytes - 8]
    cmp [r13], rdx
    jne .unmap
    lea rdx, [r13 + rdx + 8]
    lea rsi, [r13 + 8]
    lea rdi, [rel vw_prefix]
    mov ecx, vw_prefix_len
    repe cmpsb
    jne .unmap
    ; Skip the variable-length escaped vision_config string only.
    lea r8, [rdx - vw_directory_len - 2]
.metadata:
    cmp rsi, r8
    ja .unmap
    lodsb
    cmp al, 92
    jne .check_quote
    inc rsi
    jmp .metadata
.check_quote:
    cmp al, '"'
    jne .metadata
    lodsb
    cmp al, '}'
    jne .unmap
    lea rdi, [rel vw_directory]
    mov ecx, vw_directory_len
    repe cmpsb
    jne .unmap
    mov rcx, rdx
    sub rcx, rsi
    cmp rcx, 63
    ja .unmap
    mov rdi, rsi
    mov al, ' '
    repe scasb
    jne .unmap

    lea rdi, [rel vw_device]
    mov esi, vw_bytes
    call cuMemAlloc_v2
    test eax, eax
    jnz .unmap
    mov rdi, [rel vw_device]
    lea rsi, [r13 + r12 - vw_bytes]
    mov edx, vw_bytes
    call cuMemcpyHtoD_v2
    test eax, eax
    jz .publish
    mov rdi, [rel vw_device]
    call cuMemFree_v2
    mov qword [rel vw_device], 0
    jmp .unmap
.publish:
    lea rsi, [rel vw_table]
    lea rdi, [rel vw_blocks]
    mov ecx, vw_count
.scatter:
    mov edx, [rsi]
    mov eax, [rsi + 4]
    add rax, [rel vw_device]
    mov [rdi + rdx], rax
    add rsi, 8
    dec ecx
    jnz .scatter
    xor ebx, ebx
.unmap:
    mov rdi, r13
    mov rsi, r12
    mov eax, 11
    syscall
    mov eax, ebx
    jmp .done
.close_fail:
    mov edi, ebx
    mov eax, 3
    syscall
.fail:
    mov eax, -1
.done:
    pop r13
    pop r12
    pop rbx
    ret
