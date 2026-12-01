; CPU idle power policy constants shared by kernel/power_caps.asm,
; kernel/power.asm, and host unit tests in input/keymap_test.asm.

; MWAIT C-state hints (EAX[7:4] = C-state - 1, EAX[3:0] = sub-state).
%define POWER_MWAIT_HINT_NONE   0xFFFFFFFF
%define POWER_MWAIT_HINT_C1     0x00000000
%define POWER_MWAIT_HINT_C1E    0x00000001
%define POWER_MWAIT_HINT_C2     0x00000010
%define POWER_MWAIT_HINT_C3     0x00000020
%define POWER_MWAIT_HINT_C6     0x00000020
%define POWER_MWAIT_HINT_C7     0x00000030
%define POWER_MWAIT_HINT_C8     0x00000040
%define POWER_MWAIT_HINT_C9     0x00000050
%define POWER_MWAIT_HINT_C10    0x00000060

; CPUID feature bits used by power_caps policy helpers.
%define CPUID1_ECX_MONITOR      (1 << 3)
%define CPUID5_ECX_MWAIT_EXT    (1 << 0)
%define CPUID5_ECX_IRQ_BREAK    (1 << 1)
%define CPUID6_EAX_ARAT         (1 << 2)
%define CPUID6_EAX_HWP          (1 << 7)
%define CPUID6_EAX_HWP_EPP      (1 << 10)
%define CPUID6_EAX_HWP_PLR      (1 << 11)
%define CPUID6_EAX_HWP_REQ_MASK (CPUID6_EAX_HWP | CPUID6_EAX_HWP_EPP)

; Intel HWP MSRs and IA32_HWP_REQUEST encoding.
%define MSR_IA32_PM_ENABLE      0x770
%define MSR_IA32_HWP_CAP        0x771
%define MSR_IA32_HWP_REQUEST    0x774
%define HWP_REQ_PKG_CTRL_BIT    42
%define HWP_EPP_SHIFT           24
%define HWP_EPP_PERF            0x00        ; max performance (inference)
%define HWP_EPP_IDLE            0xFF        ; max energy savings (prompt idle)

; Local APIC one-shot wake timer settings (adaptive 4 ms typing / 16 ms rest).
%define POWER_POLL_FAST_US      4000        ; 4 ms while actively typing
%define POWER_POLL_DEEP_US      16000       ; 16 ms when prompt is quiet
%define POWER_POLL_US           POWER_POLL_FAST_US
%define POWER_ACTIVE_WINDOW_MS  500
%define POWER_APIC_DCR_16       0x03        ; divide APIC timer clock by 16
%define POWER_APIC_VEC_TIMER    0x30        ; IDT vector 48
%define POWER_APIC_VEC_SPURIOUS 0xFF        ; matches smp.asm SVR |= 0x1FF
