; Power telemetry records shared by kernel/power_stat.asm (pure arithmetic and
; text), kernel/power_meter.asm (the MSR reader), and the host tests.
;
; A PowerSample is everything read at one instant. A PowerView is what two
; samples say about the time between them.

%define POWER_HAS_ENERGY  (1 << 0)      ; RAPL package energy counter
%define POWER_HAS_CLOCKS  (1 << 1)      ; IA32_MPERF and IA32_APERF
%define POWER_HAS_CORE_C  (1 << 2)      ; core C6/C7 residency
%define POWER_HAS_PKG_C   (1 << 3)      ; package C2..C10 residency
%define POWER_HAS_TEMP    (1 << 4)      ; package or core temperature
%define POWER_HAS_MHZ     (1 << 5)      ; view only: the core ran long enough to rate

; The status line is cut to the panel width; this is the widest it gets.
%define POWER_LINE_MAX    96

struc PowerSample
    .tsc:          resq 1
    .energy:       resq 1               ; raw counter; only the low 32 bits count
    .mperf:        resq 1
    .aperf:        resq 1
    .core_deep:    resq 1               ; TSC ticks this core spent in C6 or deeper
    .pkg_deep:     resq 1               ; TSC ticks the package spent in C2 or deeper
    .tsc_hz:       resq 1
    .has:          resd 1
    .energy_shift: resd 1               ; joules = counter >> shift
    .temp_c:       resd 1
    .asleep:       resd 1               ; worker cores inside mwait right now
    .workers:      resd 1
    .reserved:     resd 1
endstruc

struc PowerView
    .has:           resd 1
    .deciwatts:     resd 1
    .busy_pct:      resd 1
    .mhz:           resd 1
    .core_deep_pct: resd 1
    .pkg_deep_pct:  resd 1
    .temp_c:        resd 1
    .asleep:        resd 1
    .workers:       resd 1
    .reserved:      resd 1
endstruc
