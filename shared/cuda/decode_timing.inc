; Hooks into decode_timing.c. Mirrors decode_timing.h.
; Every hook preserves all registers and flags, so it can sit anywhere in
; hand-written assembly. Builds without MOE_ACCOUNT compile them away.

%define DT_INPUT      0
%define DT_LAUNCH     1
%define DT_GPU_WAIT   2
%define DT_EXPERTS    3
%define DT_READAHEAD  4
%define DT_SWITCH     5
%define DT_SELECT     6
%define DT_API        7
%define DT_OTHER      8

%define DT_GPU_LINEAR  0
%define DT_GPU_FULL    1
%define DT_GPU_ROUTING 2
%define DT_GPU_EXPERTS 3
%define DT_GPU_SHARED  4

%define DT_BYTES 288

%ifdef MOE_ACCOUNT
extern decode_timing_active, decode_timing_sampling, decode_timing_guard
extern decode_timing_enable, decode_timing_reset, decode_timing_finish
extern decode_timing_begin_token, decode_timing_enter, decode_timing_routed
extern decode_timing_leave_device, decode_timing_arrive_device
extern decode_timing_end_token, decode_timing_gpu_begin, decode_timing_gpu_end
extern pf_installed

; %1 gate byte, %2 target, %3 32-bit argument, %4 stream symbol or empty.
%macro DT_HOOK 3-4 {}
    pushfq
    cmp     byte [rel %1], 0
    je      %%skip
    push    rax
    push    rdi
    push    rsi
    mov     edi, %3
%ifnempty %4
    mov     rsi, [rel %4]
%endif
    lea     rax, [rel %2]
    call    decode_timing_guard
    pop     rsi
    pop     rdi
    pop     rax
%%skip:
    popfq
%endmacro

%macro DT_CALL 1-2 0
    DT_HOOK decode_timing_active, %1, {%2}
%endmacro

%macro DT_ENTER 1
    DT_CALL decode_timing_enter, %1
%endmacro

%macro DT_DEVICE 1
    DT_CALL %1, {[rel pf_installed]}
%endmacro

%macro DT_GPU_BEGIN 1
    DT_HOOK decode_timing_sampling, decode_timing_gpu_begin, %1, g_stream
%endmacro

%macro DT_GPU_END 0
    DT_HOOK decode_timing_sampling, decode_timing_gpu_end, 0
%endmacro

%else
%macro DT_CALL 1-2
%endmacro
%macro DT_ENTER 1
%endmacro
%macro DT_DEVICE 1
%endmacro
%macro DT_GPU_BEGIN 1
%endmacro
%macro DT_GPU_END 0
%endmacro
%endif
