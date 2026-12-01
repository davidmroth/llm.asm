; Host checks for the pure power arithmetic and report in power_stat.asm.
; Linked into the keymap-check binary; host_test_fail prints and exits 1.

bits 64
default rel

%include "power_stat.inc"

%define TSC_HZ      2000000000
%define ALL_METRICS (POWER_HAS_ENERGY | POWER_HAS_CLOCKS | POWER_HAS_CORE_C | POWER_HAS_PKG_C | POWER_HAS_TEMP)

; tsc, energy, mperf, aperf, core_deep, pkg_deep, has, temp_c, asleep, workers
%macro SAMPLE 10
    dq %1, %2, %3, %4, %5, %6, TSC_HZ
    dd %7, 14, %8, %9, %10, 0
%endmacro

; %1 = dword operand holding the actual value, %2 = expected, %3 = test name
%macro EXPECT_EQ 3
    cmp     %1, %2
    je      %%pass
    lea     rsi, [rel %%name]
    mov     edx, %%len
    jmp     host_test_fail
section .rodata
%%name: db "power stat: ", %3, 10
%%len equ $ - %%name
section .text
%%pass:
%endmacro

section .text

global test_power_stat

extern power_stat_derive
extern power_stat_format
extern host_test_fail

test_power_stat:
    call    test_it_reports_package_watts
    call    test_it_survives_an_energy_counter_wrap
    call    test_it_reports_the_busy_share
    call    test_it_reports_the_effective_mhz
    call    test_it_reports_core_and_package_residency
    call    test_it_clamps_residency_to_100
    call    test_it_omits_a_metric_missing_from_either_sample
    call    test_it_withholds_mhz_when_the_core_never_ran
    call    test_it_keeps_only_instant_figures_for_a_zero_interval
    call    test_it_formats_every_figure
    call    test_it_formats_missing_figures_as_dashes
    call    test_it_truncates_to_the_buffer
    call    test_it_writes_nothing_into_an_empty_buffer
    ret

; rdi = earlier sample, rsi = later sample.
derive:
    lea     rdx, [rel view]
    jmp     power_stat_derive

; 3 J (3 << 14 counts) in one second is 3.0 W.
test_it_reports_package_watts:
    lea     rdi, [rel s_start]
    lea     rsi, [rel s_idle]
    call    derive
    EXPECT_EQ dword [rel view + PowerView.deciwatts], 30, "watts"
    test    dword [rel view + PowerView.has], POWER_HAS_ENERGY
    setnz   al
    movzx   eax, al
    EXPECT_EQ eax, 1, "watts flag"
    ret

; 0xFFFFF000 -> 0x00003000 is 0x4000 counts: 1 J in one second.
test_it_survives_an_energy_counter_wrap:
    lea     rdi, [rel s_wrap_before]
    lea     rsi, [rel s_wrap_after]
    call    derive
    EXPECT_EQ dword [rel view + PowerView.deciwatts], 10, "energy wrap"
    ret

test_it_reports_the_busy_share:
    lea     rdi, [rel s_start]
    lea     rsi, [rel s_idle]
    call    derive
    EXPECT_EQ dword [rel view + PowerView.busy_pct], 25, "busy share"
    ret

; APERF advanced half as far as MPERF: the core ran at half the TSC rate.
test_it_reports_the_effective_mhz:
    lea     rdi, [rel s_start]
    lea     rsi, [rel s_idle]
    call    derive
    EXPECT_EQ dword [rel view + PowerView.mhz], 1000, "effective mhz"
    ret

test_it_reports_core_and_package_residency:
    lea     rdi, [rel s_start]
    lea     rsi, [rel s_idle]
    call    derive
    EXPECT_EQ dword [rel view + PowerView.core_deep_pct], 70, "core residency"
    EXPECT_EQ dword [rel view + PowerView.pkg_deep_pct], 40, "package residency"
    ret

; Counters are read one after another, so a delta can overshoot the interval.
test_it_clamps_residency_to_100:
    lea     rdi, [rel s_start]
    lea     rsi, [rel s_overshoot]
    call    derive
    EXPECT_EQ dword [rel view + PowerView.core_deep_pct], 100, "residency clamp"
    EXPECT_EQ dword [rel view + PowerView.busy_pct], 100, "busy clamp"
    ret

test_it_omits_a_metric_missing_from_either_sample:
    lea     rdi, [rel s_bare]
    lea     rsi, [rel s_idle]
    call    derive
    EXPECT_EQ dword [rel view + PowerView.has], POWER_HAS_TEMP, "missing metric"
    ret

test_it_withholds_mhz_when_the_core_never_ran:
    lea     rdi, [rel s_start]
    lea     rsi, [rel s_asleep]
    call    derive
    mov     eax, [rel view + PowerView.has]
    and     eax, POWER_HAS_MHZ | POWER_HAS_CLOCKS
    EXPECT_EQ eax, POWER_HAS_CLOCKS, "mhz without run time"
    EXPECT_EQ dword [rel view + PowerView.busy_pct], 0, "busy without run time"
    ret

test_it_keeps_only_instant_figures_for_a_zero_interval:
    lea     rdi, [rel s_idle]
    lea     rsi, [rel s_idle]
    call    derive
    EXPECT_EQ dword [rel view + PowerView.has], POWER_HAS_TEMP, "zero interval"
    EXPECT_EQ dword [rel view + PowerView.temp_c], 41, "instant temperature"
    EXPECT_EQ dword [rel view + PowerView.asleep], 15, "instant sleepers"
    EXPECT_EQ dword [rel view + PowerView.workers], 15, "instant workers"
    ret

test_it_formats_every_figure:
    lea     rdi, [rel v_full]
    lea     rsi, [rel line]
    lea     rdx, [rel line + POWER_LINE_MAX]
    call    power_stat_format
    EXPECT_EQ eax, full_len, "full line length"
    lea     rsi, [rel full_text]
    call    line_matches
    EXPECT_EQ eax, 1, "full line text"
    ret

test_it_formats_missing_figures_as_dashes:
    lea     rdi, [rel v_blind]
    lea     rsi, [rel line]
    lea     rdx, [rel line + POWER_LINE_MAX]
    call    power_stat_format
    lea     rsi, [rel blind_text]
    call    line_matches
    EXPECT_EQ eax, 1, "dashes"
    ret

; Eight bytes hold seven characters and the NUL; the guard byte stays put.
test_it_truncates_to_the_buffer:
    mov     byte [rel line + 8], 0x5A
    lea     rdi, [rel v_full]
    lea     rsi, [rel line]
    lea     rdx, [rel line + 8]
    call    power_stat_format
    EXPECT_EQ eax, 7, "truncated length"
    movzx   eax, byte [rel line + 7]
    EXPECT_EQ eax, 0, "truncated terminator"
    movzx   eax, byte [rel line + 8]
    EXPECT_EQ eax, 0x5A, "truncation guard"
    ret

test_it_writes_nothing_into_an_empty_buffer:
    mov     byte [rel line], 0x5A
    lea     rdi, [rel v_full]
    lea     rsi, [rel line]
    lea     rdx, [rel line]
    call    power_stat_format
    EXPECT_EQ eax, 0, "empty buffer length"
    movzx   eax, byte [rel line]
    EXPECT_EQ eax, 0x5A, "empty buffer guard"
    ret

; rsi = expected cstring. eax = 1 when `line` holds exactly that text.
line_matches:
    lea     rdi, [rel line]
.next:
    mov     al, [rsi]
    cmp     al, [rdi]
    jne     .no
    inc     rsi
    inc     rdi
    test    al, al
    jnz     .next
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

section .rodata
align 8
; One second apart. The later sample: 3 J, 25% busy at half speed,
; 70% core residency, 40% package residency.
s_start:
    SAMPLE 1000, 5000, 0, 0, 0, 0, ALL_METRICS, 40, 15, 15
s_idle:
    SAMPLE 1000 + TSC_HZ, 5000 + (3 << 14), TSC_HZ / 4, TSC_HZ / 8, TSC_HZ / 10 * 7, TSC_HZ / 10 * 4, ALL_METRICS, 41, 15, 15
s_overshoot:
    SAMPLE 1000 + TSC_HZ, 5000, TSC_HZ + 4096, TSC_HZ, TSC_HZ + 4096, 0, ALL_METRICS, 41, 0, 15
s_asleep:
    SAMPLE 1000 + TSC_HZ, 5000, 0, 0, TSC_HZ, TSC_HZ, ALL_METRICS, 30, 15, 15
s_bare:
    SAMPLE 1000, 0, 0, 0, 0, 0, 0, 0, 0, 15
s_wrap_before:
    SAMPLE 0, 0xFFFFF000, 0, 0, 0, 0, POWER_HAS_ENERGY, 0, 0, 0
s_wrap_after:
    SAMPLE TSC_HZ, 0x00003000, 0, 0, 0, 0, POWER_HAS_ENERGY, 0, 0, 0

v_full:
    dd ALL_METRICS | POWER_HAS_MHZ, 34, 1, 800, 97, 85, 41, 15, 15, 0
v_blind:
    dd 0, 0, 0, 0, 0, 0, 0, 0, 1, 0

full_text:  db "pwr 3.4 W  cpu0 busy 1% 800 MHz c6 97%  aps asleep 15/15  pkg c2+ 85%  41 C", 0
full_len    equ $ - full_text - 1
blind_text: db "pwr -- W  cpu0 busy --% -- MHz c6 --%  aps asleep 0/1  pkg c2+ --%  -- C", 0

section .bss
alignb 8
view: resb PowerView_size
line: resb POWER_LINE_MAX + 8
