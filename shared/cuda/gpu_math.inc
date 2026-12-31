; Hooks into gpu_math.c. Requires decode_timing.inc. Every hook preserves all
; registers and flags. Only the Flash Next serial decode build uses them.

%ifdef MOE_ACCOUNT
%ifndef EXPERIMENTAL_DECODE_PAIR
%ifndef EXPERT_LOOKAHEAD
%define GPU_MATH 1
%endif
%endif
%endif

%ifdef GPU_MATH
extern gpu_math_active, gpu_math_early_gate, gpu_math_register, gpu_math_load_card, gpu_math_launch
extern gpu_math_expect_inject, gpu_math_flush, gpu_math_begin_reply, gpu_math_end_reply
extern gpu_math_begin_prefill, gpu_math_end_prefill, prefill_math_active, prefill_math_launch
extern gpu_math_begin_pass, gpu_math_end_pass, gpu_math_arrive, gpu_math_leave, gpu_math_drained

%macro GM_SAVE 0
    pushfq
    push    rax
    push    rdi
    push    rsi
%endmacro
%macro GM_CALL 1
    lea     rax, [rel %1]
    call    decode_timing_guard
    pop     rsi
    pop     rdi
    pop     rax
    popfq
%endmacro
%macro GM_ALWAYS 1
    GM_SAVE
    GM_CALL %1
%endmacro
%macro GM_ACTIVE 1
    pushfq
    cmp     byte [rel gpu_math_active], 0
    je      %%skip
    push    rax
    push    rdi
    push    rsi
    lea     rax, [rel %1]
    call    decode_timing_guard
    pop     rsi
    pop     rdi
    pop     rax
%%skip:
    popfq
%endmacro
%macro PM_ARGS 2
    GM_SAVE
    mov     edi, %2
    GM_CALL %1
%endmacro
; %1 target, %2 and %3 are instruction bodies that load rdi and rsi.
%macro GM_ARGS 3
    GM_SAVE
    %2
    %3
    GM_CALL %1
%endmacro
%else
%macro GM_ALWAYS 1
%endmacro
%macro GM_ACTIVE 1
%endmacro
%macro GM_ARGS 3
%endmacro
%macro PM_ARGS 2
%endmacro
%endif
