; Hooks into prefill_timing.c. Mirrors prefill_timing.h and requires
; decode_timing.inc. Every hook preserves all registers and flags.

%define PT_GPU_MATH     0
%define PT_INPUT        3
%define PT_BOOKKEEPING  4
%define PT_OTHER        5

%define PT_WORK_PROJECTIONS 0
%define PT_WORK_EXPERTS     1
%define PT_WORK_MIXING      2
%define PT_WORK_ROUTING     3
%define PT_WORK_LINEAR      4
%define PT_WORK_FULL        5
%define PT_WORK_SHARED      6

%define PT_BYTES 312

%ifdef MOE_ACCOUNT
extern prefill_timing_active, prefill_timing_sampling
extern prefill_timing_enable, prefill_timing_reset, prefill_timing_finish
extern prefill_timing_begin_grant, prefill_timing_end_grant
extern prefill_timing_enter, prefill_timing_interrupt, prefill_timing_resume
extern prefill_timing_begin_layer, prefill_timing_mark, prefill_timing_routed
extern prefill_timing_begin_waves, prefill_timing_end_waves

; %1 gate byte, %2 target, %3 value packed above the installed device.
%macro PT_HOOK 3
    pushfq
    cmp     byte [rel %1], 0
    je      %%skip
    push    rax
    push    rdi
    push    rsi
    mov     edi, [rel pf_installed]
    or      edi, (%3) << 16
    lea     rax, [rel %2]
    call    decode_timing_guard
    pop     rsi
    pop     rdi
    pop     rax
%%skip:
    popfq
%endmacro

%macro PT_CALL 1
    PT_HOOK prefill_timing_active, %1, 0
%endmacro
%macro PT_ENTER 1
    PT_HOOK prefill_timing_active, prefill_timing_enter, %1
%endmacro
%macro PT_INTERRUPT 1
    PT_HOOK prefill_timing_active, prefill_timing_interrupt, %1
%endmacro
%macro PT_LAYER 0
    DT_HOOK prefill_timing_active, prefill_timing_begin_layer, {[rel pf_installed]}, g_stream
%endmacro
%macro PT_MARK 1
    PT_HOOK prefill_timing_sampling, prefill_timing_mark, %1
%endmacro
%else
%macro PT_CALL 1
%endmacro
%macro PT_ENTER 1
%endmacro
%macro PT_INTERRUPT 1
%endmacro
%macro PT_LAYER 0
%endmacro
%macro PT_MARK 1
%endmacro
%endif
