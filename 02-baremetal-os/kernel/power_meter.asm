; Live power meter. Once a second the boot core reads its own energy,
; frequency, C-state, and temperature counters and shows them on the status
; row, so the effect of idling at the prompt can be read off the panel.
;
; This file only reads hardware. The arithmetic and the text are in
; kernel/power_stat.asm, which the host tests cover.

bits 64
default rel

%include "power_stat.inc"

%define MSR_IA32_MPERF              0x0E7
%define MSR_IA32_APERF              0x0E8
%define MSR_IA32_THERM_STATUS       0x19C
%define MSR_TEMPERATURE_TARGET      0x1A2
%define MSR_IA32_PKG_THERM_STATUS   0x1B1
%define MSR_PKG_C3_RESIDENCY        0x3F8
%define MSR_PKG_C6_RESIDENCY        0x3F9
%define MSR_PKG_C7_RESIDENCY        0x3FA
%define MSR_CORE_C6_RESIDENCY       0x3FD
%define MSR_CORE_C7_RESIDENCY       0x3FE
%define MSR_RAPL_POWER_UNIT         0x606
%define MSR_PKG_C2_RESIDENCY        0x60D
%define MSR_PKG_ENERGY_STATUS       0x611
%define MSR_PKG_C8_RESIDENCY        0x630
%define MSR_PKG_C9_RESIDENCY        0x631
%define MSR_PKG_C10_RESIDENCY       0x632

%define THERM_READING_VALID_BIT     31
%define METER_PERIOD_US             1000000
%define METER_ALL_METRICS           (POWER_HAS_ENERGY | POWER_HAS_CLOCKS | POWER_HAS_CORE_C | POWER_HAS_PKG_C | POWER_HAS_TEMP)

; One counter MSR, the PowerSample field it adds into, and the metric it backs.
struc MeterCounter
    .msr:   resd 1
    .field: resd 1
    .has:   resd 1
    .live:  resd 1                      ; set by the probe when the MSR exists
endstruc

%macro COUNTER 3
    dd %1, %2, %3, 0
%endmacro

section .text

global power_meter_init
global power_meter_tick

extern msr_try_read
extern power_stat_derive
extern power_stat_format
extern console_status_write
extern tsc_deadline_us
extern g_tsc_hz
extern g_smp_online_cpus
extern g_workers_asleep

; void power_meter_init(void)
; Finds the counters this CPU has and shows a first line. Run on the boot
; core after smp_init so the worker count is final.
power_meter_init:
    call    meter_probe_counters
    call    meter_read_energy_unit
    call    meter_read_tjmax
    lea     rdi, [rel meter_prev]
    call    meter_sample
    lea     rdi, [rel meter_prev]
    lea     rsi, [rel meter_prev]
    call    meter_show
    call    meter_arm
    mov     byte [rel meter_ready], 1
    ret

; void power_meter_tick(void)
; Called from the prompt idle loop and between generated tokens. Returns at
; once until the next refresh is due.
power_meter_tick:
    cmp     byte [rel meter_ready], 0
    je      .ret
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, [rel meter_due_tsc]
    jae     meter_refresh
.ret:
    ret

meter_refresh:
    lea     rdi, [rel meter_now]
    call    meter_sample
    lea     rdi, [rel meter_prev]
    lea     rsi, [rel meter_now]
    call    meter_show
    cld
    lea     rsi, [rel meter_now]
    lea     rdi, [rel meter_prev]
    mov     ecx, PowerSample_size / 8
    rep     movsq
    jmp     meter_arm

meter_arm:
    mov     edi, METER_PERIOD_US
    call    tsc_deadline_us
    mov     [rel meter_due_tsc], rax
    ret

; rdi = earlier PowerSample*, rsi = later PowerSample*.
meter_show:
    lea     rdx, [rel meter_view]
    call    power_stat_derive
    lea     rdi, [rel meter_view]
    lea     rsi, [rel meter_line]
    lea     rdx, [rel meter_line + POWER_LINE_MAX]
    call    power_stat_format
    lea     rdi, [rel meter_line]
    jmp     console_status_write

; Marks each counter MSR this CPU implements. A missing one costs a single
; fault here instead of one per refresh.
meter_probe_counters:
    push    rbx
    lea     rbx, [rel meter_counters]
.next:
    mov     edi, [rbx + MeterCounter.msr]
    test    edi, edi
    jz      .done
    call    msr_try_read
    mov     [rbx + MeterCounter.live], edx
    add     rbx, MeterCounter_size
    jmp     .next
.done:
    pop     rbx
    ret

; RAPL counts energy in units of 1 / 2^ESU joules. A unit register that is
; absent or reads zero (hypervisors) means there is no usable energy counter.
meter_read_energy_unit:
    mov     dword [rel meter_energy_shift], 0
    mov     dword [rel meter_metrics], METER_ALL_METRICS ^ POWER_HAS_ENERGY
    mov     edi, MSR_RAPL_POWER_UNIT
    call    msr_try_read
    test    edx, edx
    jz      .ret
    shr     eax, 8
    and     eax, 0x1F
    jz      .ret
    mov     [rel meter_energy_shift], eax
    mov     dword [rel meter_metrics], METER_ALL_METRICS
.ret:
    ret

; Thermal status registers report degrees below TjMax, so TjMax is needed to
; turn them into a temperature. Zero means unknown.
meter_read_tjmax:
    mov     dword [rel meter_tjmax], 0
    mov     edi, MSR_TEMPERATURE_TARGET
    call    msr_try_read
    test    edx, edx
    jz      .ret
    shr     eax, 16
    and     eax, 0xFF
    mov     [rel meter_tjmax], eax
.ret:
    ret

; rdi = PowerSample* to fill.
meter_sample:
    push    rbx
    push    r12
    mov     rbx, rdi
    cld
    mov     ecx, PowerSample_size / 8
    xor     eax, eax
    rep     stosq
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rbx + PowerSample.tsc], rax
    lea     r12, [rel meter_counters]
.next:
    cmp     dword [r12 + MeterCounter.msr], 0
    je      .fixed
    call    meter_add_counter
    add     r12, MeterCounter_size
    jmp     .next
.fixed:
    mov     eax, [rel meter_metrics]
    and     [rbx + PowerSample.has], eax
    call    meter_fill_scale
    call    meter_fill_temperature
    pop     r12
    pop     rbx
    ret

; r12 = MeterCounter*, rbx = PowerSample*. Several residency MSRs add into
; one field, which is why this adds instead of storing.
meter_add_counter:
    cmp     dword [r12 + MeterCounter.live], 0
    je      .ret
    mov     edi, [r12 + MeterCounter.msr]
    call    msr_try_read
    test    edx, edx
    jz      .ret
    mov     ecx, [r12 + MeterCounter.field]
    add     [rbx + rcx], rax
    mov     ecx, [r12 + MeterCounter.has]
    or      [rbx + PowerSample.has], ecx
.ret:
    ret

; rbx = PowerSample*. Calibration and the worker sleep count.
meter_fill_scale:
    mov     rax, [rel g_tsc_hz]
    mov     [rbx + PowerSample.tsc_hz], rax
    mov     eax, [rel meter_energy_shift]
    mov     [rbx + PowerSample.energy_shift], eax
    mov     eax, [rel g_workers_asleep]
    mov     [rbx + PowerSample.asleep], eax
    mov     eax, [rel g_smp_online_cpus]
    dec     eax
    mov     [rbx + PowerSample.workers], eax
    ret

; rbx = PowerSample*. Package reading when the CPU has one, this core's
; otherwise.
meter_fill_temperature:
    cmp     dword [rel meter_tjmax], 0
    je      .ret
    mov     edi, MSR_IA32_PKG_THERM_STATUS
    call    meter_read_margin
    test    edx, edx
    jnz     .have
    mov     edi, MSR_IA32_THERM_STATUS
    call    meter_read_margin
    test    edx, edx
    jz      .ret
.have:
    mov     ecx, [rel meter_tjmax]
    sub     ecx, eax
    jb      .ret
    mov     [rbx + PowerSample.temp_c], ecx
    or      dword [rbx + PowerSample.has], POWER_HAS_TEMP
.ret:
    ret

; edi = thermal status MSR. eax = degrees below TjMax, edx = 1 when valid.
meter_read_margin:
    call    msr_try_read
    test    edx, edx
    jz      .no
    bt      eax, THERM_READING_VALID_BIT
    jnc     .no
    shr     eax, 16
    and     eax, 0x7F
    mov     edx, 1
    ret
.no:
    xor     eax, eax
    xor     edx, edx
    ret

section .data
align 8
meter_counters:
    COUNTER MSR_PKG_ENERGY_STATUS, PowerSample.energy,    POWER_HAS_ENERGY
    COUNTER MSR_IA32_MPERF,        PowerSample.mperf,     POWER_HAS_CLOCKS
    COUNTER MSR_IA32_APERF,        PowerSample.aperf,     POWER_HAS_CLOCKS
    COUNTER MSR_CORE_C6_RESIDENCY, PowerSample.core_deep, POWER_HAS_CORE_C
    COUNTER MSR_CORE_C7_RESIDENCY, PowerSample.core_deep, POWER_HAS_CORE_C
    COUNTER MSR_PKG_C2_RESIDENCY,  PowerSample.pkg_deep,  POWER_HAS_PKG_C
    COUNTER MSR_PKG_C3_RESIDENCY,  PowerSample.pkg_deep,  POWER_HAS_PKG_C
    COUNTER MSR_PKG_C6_RESIDENCY,  PowerSample.pkg_deep,  POWER_HAS_PKG_C
    COUNTER MSR_PKG_C7_RESIDENCY,  PowerSample.pkg_deep,  POWER_HAS_PKG_C
    COUNTER MSR_PKG_C8_RESIDENCY,  PowerSample.pkg_deep,  POWER_HAS_PKG_C
    COUNTER MSR_PKG_C9_RESIDENCY,  PowerSample.pkg_deep,  POWER_HAS_PKG_C
    COUNTER MSR_PKG_C10_RESIDENCY, PowerSample.pkg_deep,  POWER_HAS_PKG_C
    COUNTER 0, 0, 0

section .bss
alignb 8
meter_due_tsc:      resq 1
meter_prev:         resb PowerSample_size
meter_now:          resb PowerSample_size
meter_view:         resb PowerView_size
meter_line:         resb POWER_LINE_MAX
meter_energy_shift: resd 1
meter_tjmax:        resd 1
meter_metrics:      resd 1              ; POWER_HAS_* bits a sample may carry
meter_ready:        resb 1
