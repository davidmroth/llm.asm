; Pure power arithmetic and the one-line power report.
; No MSR, port, or screen access, so the host tests link this file.

bits 64
default rel

%include "power_stat.inc"

section .text

global power_stat_derive
global power_stat_format

extern line_putc
extern line_put
extern line_dec

; ----------------------------------------------------------------------------
; rdi = earlier PowerSample*, rsi = later PowerSample*, rdx = PowerView* out.
; A metric is reported only when both samples carry it and time has passed.
;
; Helper contract: rbx = elapsed TSC ticks, r12 = earlier, r13 = later,
; r14 = view.
; ----------------------------------------------------------------------------
power_stat_derive:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    call    stat_copy_instant
    mov     rbx, [r13 + PowerSample.tsc]
    sub     rbx, [r12 + PowerSample.tsc]
    jbe     .out
    call    stat_derive_watts
    call    stat_derive_clocks
    mov     edi, POWER_HAS_CORE_C
    mov     esi, PowerSample.core_deep
    mov     edx, PowerView.core_deep_pct
    call    stat_derive_residency
    mov     edi, POWER_HAS_PKG_C
    mov     esi, PowerSample.pkg_deep
    mov     edx, PowerView.pkg_deep_pct
    call    stat_derive_residency
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Figures that need no interval: temperature and the sleeping-worker count.
stat_copy_instant:
    mov     rdi, r14
    mov     ecx, PowerView_size / 4
    xor     eax, eax
    cld
    rep     stosd
    mov     eax, [r13 + PowerSample.has]
    and     eax, POWER_HAS_TEMP
    mov     [r14 + PowerView.has], eax
    mov     eax, [r13 + PowerSample.temp_c]
    mov     [r14 + PowerView.temp_c], eax
    mov     eax, [r13 + PowerSample.asleep]
    mov     [r14 + PowerView.asleep], eax
    mov     eax, [r13 + PowerSample.workers]
    mov     [r14 + PowerView.workers], eax
    ret

; edi = POWER_HAS_* bit. ZF clear when both samples carry it.
stat_both_have:
    mov     eax, [r12 + PowerSample.has]
    and     eax, [r13 + PowerSample.has]
    test    eax, edi
    ret

; deciwatts = counter delta * 10 * tsc_hz / (elapsed << energy_shift).
; The counter is 32 bits wide and wraps; dword subtraction absorbs one wrap.
stat_derive_watts:
    mov     edi, POWER_HAS_ENERGY
    call    stat_both_have
    jz      .ret
    mov     ecx, [r13 + PowerSample.energy_shift]
    cmp     ecx, 31
    ja      .ret
    mov     rsi, rbx
    shl     rsi, cl
    mov     rdx, rsi
    shr     rdx, cl
    cmp     rdx, rbx
    jne     .ret
    mov     eax, [r13 + PowerSample.energy]
    sub     eax, [r12 + PowerSample.energy]
    imul    rax, rax, 10
    mov     rcx, [r13 + PowerSample.tsc_hz]
    call    stat_scale
    jc      .ret
    mov     [r14 + PowerView.deciwatts], eax
    or      dword [r14 + PowerView.has], POWER_HAS_ENERGY
.ret:
    ret

; MPERF ticks at the TSC rate while the core executes, so its share of the
; interval is the busy share. APERF/MPERF is the speed the core really ran at.
stat_derive_clocks:
    mov     edi, POWER_HAS_CLOCKS
    call    stat_both_have
    jz      .ret
    mov     rdi, [r13 + PowerSample.mperf]
    sub     rdi, [r12 + PowerSample.mperf]
    mov     rax, rdi
    call    stat_percent
    mov     [r14 + PowerView.busy_pct], eax
    or      dword [r14 + PowerView.has], POWER_HAS_CLOCKS
    mov     rax, rdi
    mov     ecx, 1000000
    mul     rcx
    test    rdx, rdx
    jnz     .ret
    mov     rsi, rax
    mov     rax, [r13 + PowerSample.aperf]
    sub     rax, [r12 + PowerSample.aperf]
    mov     rcx, [r13 + PowerSample.tsc_hz]
    call    stat_scale
    jc      .ret
    mov     [r14 + PowerView.mhz], eax
    or      dword [r14 + PowerView.has], POWER_HAS_MHZ
.ret:
    ret

; edi = POWER_HAS_* bit, esi = PowerSample counter offset,
; edx = PowerView percent offset. Residency counters tick at the TSC rate.
stat_derive_residency:
    call    stat_both_have
    jz      .ret
    mov     rax, [r13 + rsi]
    sub     rax, [r12 + rsi]
    push    rdi
    push    rdx
    call    stat_percent
    pop     rdx
    pop     rdi
    mov     [r14 + rdx], eax
    or      [r14 + PowerView.has], edi
.ret:
    ret

; rax = ticks inside the interval, rbx = interval length. eax = 0..100.
stat_percent:
    mov     ecx, 100
    mov     rsi, rbx
    call    stat_scale
    jc      .full
    cmp     rax, 100
    jbe     .ret
.full:
    mov     eax, 100
.ret:
    ret

; rax = rax * rcx / rsi, rounded to nearest. CF set when the divisor is zero
; or the quotient does not fit in 64 bits.
stat_scale:
    test    rsi, rsi
    jz      .bad
    mul     rcx
    mov     rcx, rsi
    shr     rcx, 1
    add     rax, rcx
    adc     rdx, 0
    cmp     rdx, rsi
    jae     .bad
    div     rsi
    clc
    ret
.bad:
    stc
    ret

; ----------------------------------------------------------------------------
; rdi = PowerView*, rsi = dest, rdx = exclusive end.
; eax = bytes written, not counting the NUL. A short buffer is truncated, so
; the least important figures sit at the end of the line.
;
; Helper contract: r12 = view, rbx = cursor, r13 = last writable byte.
; ----------------------------------------------------------------------------
power_stat_format:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r14, rsi
    lea     r13, [rdx - 1]
    xor     eax, eax
    cmp     r14, r13
    ja      .out
    mov     rbx, r14
    mov     byte [rbx], 0
    call    stat_put_watts
    call    stat_put_core
    call    stat_put_workers
    call    stat_put_package
    mov     rax, rbx
    sub     rax, r14
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

stat_put_watts:
    lea     rsi, [rel txt_pwr]
    call    line_put
    test    dword [r12 + PowerView.has], POWER_HAS_ENERGY
    jz      .none
    mov     eax, [r12 + PowerView.deciwatts]
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    push    rdx
    mov     edi, eax
    call    line_dec
    mov     al, '.'
    call    line_putc
    pop     rdi
    call    line_dec
    jmp     .unit
.none:
    lea     rsi, [rel txt_none]
    call    line_put
.unit:
    lea     rsi, [rel txt_watts]
    jmp     line_put

stat_put_core:
    lea     rsi, [rel txt_busy]
    call    line_put
    mov     edi, POWER_HAS_CLOCKS
    mov     esi, [r12 + PowerView.busy_pct]
    call    stat_put_figure
    lea     rsi, [rel txt_pct_gap]
    call    line_put
    mov     edi, POWER_HAS_MHZ
    mov     esi, [r12 + PowerView.mhz]
    call    stat_put_figure
    lea     rsi, [rel txt_mhz]
    call    line_put
    mov     edi, POWER_HAS_CORE_C
    mov     esi, [r12 + PowerView.core_deep_pct]
    call    stat_put_figure
    mov     al, '%'
    jmp     line_putc

stat_put_workers:
    lea     rsi, [rel txt_asleep]
    call    line_put
    mov     edi, [r12 + PowerView.asleep]
    call    line_dec
    mov     al, '/'
    call    line_putc
    mov     edi, [r12 + PowerView.workers]
    jmp     line_dec

stat_put_package:
    lea     rsi, [rel txt_pkg]
    call    line_put
    mov     edi, POWER_HAS_PKG_C
    mov     esi, [r12 + PowerView.pkg_deep_pct]
    call    stat_put_figure
    lea     rsi, [rel txt_pct_wide]
    call    line_put
    mov     edi, POWER_HAS_TEMP
    mov     esi, [r12 + PowerView.temp_c]
    call    stat_put_figure
    lea     rsi, [rel txt_celsius]
    jmp     line_put

; edi = POWER_HAS_* bit, esi = value. Prints "--" when the view lacks it.
stat_put_figure:
    test    [r12 + PowerView.has], edi
    jz      .none
    mov     edi, esi
    jmp     line_dec
.none:
    lea     rsi, [rel txt_none]
    jmp     line_put

section .rodata
txt_pwr:      db "pwr ", 0
txt_none:     db "--", 0
txt_watts:    db " W", 0
txt_busy:     db "  cpu0 busy ", 0
txt_pct_gap:  db "% ", 0
txt_mhz:      db " MHz c6 ", 0
txt_asleep:   db "  aps asleep ", 0
txt_pkg:      db "  pkg c2+ ", 0
txt_pct_wide: db "%  ", 0
txt_celsius:  db " C", 0
