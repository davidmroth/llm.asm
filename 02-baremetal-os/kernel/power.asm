; ============================================================================
; kernel/power.asm — Bare-Metal CPU Idle Power Management
;
;   1. Probes CPUID leaves 1/5/6 and architecturally enables Intel HWP
;      (IA32_PM_ENABLE[0]=1) on both P-cores and E-cores when supported.
;   2. Remaps & masks the legacy 8259 PIC, masks all MADT I/O APIC redirection
;      lines + unused Local APIC LVTs, drains stale pending IRQs, and calibrates
;      a Local APIC one-shot timer (4 ms active typing / 16 ms quiet idle).
;   3. Drops ALL 16 cores to Lowest_Performance (400 MHz, EPP=0xFF) + deep
;      MWAIT (up to C10, 0x60) at the prompt, and restores Highest_Performance
;      (full turbo, EPP=0x00) + zero-latency spin during run_inference.
; ============================================================================

bits 64
default rel

%include "os_constants.inc"
%include "power_caps.inc"

extern g_tsc_hz
extern g_smp_apic_base
extern g_ioapic_addrs
extern g_n_ioapics
extern mmio_map_uc
extern pit_delay_us
extern tp_set_idle
extern write_cstr
extern write_u64
extern write_hex64_raw

extern power_select_mwait_hint
extern power_mwait_irq_break
extern power_boot_mwait_hint
extern power_hwp_supported
extern power_hwp_usable
extern power_hwp_pack_request
extern power_apic_ticks_for_us

section .text

global power_init_caps
global power_ap_init
global power_init_timer
global power_print_status
global power_idle_enter
global power_idle_exit
global power_note_activity
global power_boot_idle_wait
global power_ap_mwait
global power_ap_wake
global g_workers_asleep

; ----------------------------------------------------------------------------
; void power_init_caps(void)
; Detects MWAIT hints, ARAT, and HWP support on BSP before smp_init.
; ----------------------------------------------------------------------------
power_init_caps:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     dword [rel g_mwait_worker_hint], POWER_MWAIT_HINT_NONE
    mov     dword [rel g_mwait_boot_hint], POWER_MWAIT_HINT_NONE
    mov     dword [rel g_mwait_irq_break], 0
    mov     dword [rel g_hwp_usable], 0
    mov     dword [rel g_leaf6_eax], 0
    mov     dword [rel g_apic_ticks_fast], 0
    mov     dword [rel g_apic_ticks_deep], 0
    mov     dword [rel g_masked_ioapics], 0

    xor     eax, eax
    cpuid
    mov     r15d, eax

    mov     eax, 1
    cpuid
    mov     r12d, ecx                   ; leaf1_ecx

    xor     r13d, r13d
    xor     r14d, r14d
    cmp     r15d, 5
    jb      .leaf6
    mov     eax, 5
    xor     ecx, ecx
    cpuid
    mov     r13d, ecx                   ; leaf5_ecx
    mov     r14d, edx                   ; leaf5_edx

.leaf6:
    xor     eax, eax
    cmp     r15d, 6
    jb      .apply
    mov     eax, 6
    xor     ecx, ecx
    cpuid
.apply:
    mov     r15d, eax                   ; leaf6_eax
    mov     [rel g_leaf6_eax], eax

    mov     edi, r12d
    mov     esi, r13d
    mov     edx, r14d
    call    power_select_mwait_hint
    mov     [rel g_mwait_worker_hint], eax

    mov     edi, r12d
    mov     esi, r13d
    call    power_mwait_irq_break
    mov     [rel g_mwait_irq_break], eax

    mov     edi, [rel g_mwait_worker_hint]
    mov     esi, r15d
    call    power_boot_mwait_hint
    mov     [rel g_mwait_boot_hint], eax

    xor     edi, edi                    ; tid = 0 (BSP)
    call    enable_core_hwp
    mov     [rel g_hwp_usable], eax

    call    power_note_activity

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void power_ap_init(uint32 tid in edi)
; Enables HWP on each AP core and caches its own IA32_HWP_CAPABILITIES (hybrid
; P-cores and E-cores advertise distinct Lowest/Highest ratios).
; ----------------------------------------------------------------------------
power_ap_init:
    cmp     edi, OS_MAX_CPUS
    jae     .ret
    cmp     dword [rel g_hwp_usable], 0
    je      .ret
    jmp     enable_core_hwp
.ret:
    ret

; Internal: enable_core_hwp(uint32 tid in edi) -> eax = 1 if usable
enable_core_hwp:
    push    rbx
    mov     ebx, edi
    mov     edi, [rel g_leaf6_eax]
    call    power_hwp_supported
    test    eax, eax
    jz      .no

    mov     ecx, MSR_IA32_PM_ENABLE
    rdmsr
    test    eax, 1
    jnz     .enabled
    or      eax, 1
    wrmsr
    rdmsr
.enabled:
    shl     rdx, 32
    or      rax, rdx
    mov     edi, [rel g_leaf6_eax]
    mov     rsi, rax
    call    power_hwp_usable
    test    eax, eax
    jz      .no

    mov     ecx, MSR_IA32_HWP_CAP
    rdmsr                               ; eax = [Lowest:Eff:Guar:Highest]
    lea     rcx, [rel g_core_hwp_caps]
    mov     [rcx + rbx * 4], eax
    lea     rcx, [rel g_core_idle_hwp]
    mov     byte [rcx + rbx], 0
    mov     eax, 1
    pop     rbx
    ret
.no:
    xor     eax, eax
    pop     rbx
    ret

; Internal: apply_core_hwp(uint32 tid in edi, uint32 idle_flag in esi)
apply_core_hwp:
    cmp     dword [rel g_hwp_usable], 0
    je      .ret
    cmp     edi, OS_MAX_CPUS
    jae     .ret
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12d, esi
    mov     ecx, MSR_IA32_HWP_REQUEST
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    mov     rdi, rax
    lea     rcx, [rel g_core_hwp_caps]
    mov     esi, [rcx + rbx * 4]
    mov     edx, [rel g_leaf6_eax]
    mov     ecx, r12d
    call    power_hwp_pack_request
    mov     rdx, rax
    shr     rdx, 32
    mov     ecx, MSR_IA32_HWP_REQUEST
    wrmsr
    lea     rcx, [rel g_core_idle_hwp]
    mov     [rcx + rbx], r12b
    pop     r12
    pop     rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; void power_init_timer(void)
; Masks 8259 PIC + MADT I/O APICs + stray LVTs, drains stale IRR bits so
; mwait(ecx=1) never wakes early, and calibrates the Local APIC timer.
; ----------------------------------------------------------------------------
power_init_timer:
    call    pic_remap_and_mask
    call    ioapic_mask_all
    call    lapic_quiet_and_drain
    jmp     calibrate_apic_timer

pic_remap_and_mask:
    mov     al, 0x11
    out     PIC1_CMD, al
    out     0x80, al
    out     PIC2_CMD, al
    out     0x80, al

    mov     al, 0x20
    out     PIC1_DATA, al
    out     0x80, al
    mov     al, 0x28
    out     PIC2_DATA, al
    out     0x80, al

    mov     al, 0x04
    out     PIC1_DATA, al
    out     0x80, al
    mov     al, 0x02
    out     PIC2_DATA, al
    out     0x80, al

    mov     al, 0x01
    out     PIC1_DATA, al
    out     0x80, al
    out     PIC2_DATA, al
    out     0x80, al

    mov     al, 0xFF
    out     PIC1_DATA, al
    out     PIC2_DATA, al
    ret

; Internal: mask every redirection entry on all MADT I/O APICs (or 0xFEC00000).
ioapic_mask_all:
    push    rbx
    push    r12
    push    r13
    mov     dword [rel g_masked_ioapics], 0
    mov     r12d, [rel g_n_ioapics]
    test    r12d, r12d
    jnz     .have_list
    mov     dword [rel fallback_ioapic], IOAPIC_DEFAULT_BASE
    lea     r13, [rel fallback_ioapic]
    mov     r12d, 1
    jmp     .loop
.have_list:
    lea     r13, [rel g_ioapic_addrs]
.loop:
    test    r12d, r12d
    jz      .done
    dec     r12d
    mov     edi, [r13]
    add     r13, 4
    test    edi, edi
    jz      .loop
    mov     rbx, rdi
    cmp     edi, 0xFE000000
    jae     .mapped
    mov     rsi, 0x1000
    call    mmio_map_uc
    test    rax, rax
    jz      .loop
    mov     rbx, rax
.mapped:
    mov     dword [rbx], IOAPIC_REG_VER
    mov     eax, [rbx + 0x10]
    cmp     eax, 0xFFFFFFFF
    je      .loop
    shr     eax, 16
    and     eax, 0xFF
    cmp     eax, 119
    jbe     .ver_ok
    mov     eax, 119
.ver_ok:
    xor     ecx, ecx
.pin_lp:
    cmp     ecx, eax
    ja      .ioapic_ok
    lea     edx, [IOAPIC_REDTBL_BASE + rcx * 2]
    mov     [rbx], edx
    mov     r8d, [rbx + 0x10]
    or      r8d, IOAPIC_RTE_MASKED
    mov     [rbx], edx
    mov     [rbx + 0x10], r8d
    inc     ecx
    jmp     .pin_lp
.ioapic_ok:
    inc     dword [rel g_masked_ioapics]
    jmp     .loop
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: mask unused Local APIC LVT sources and drain any latched IRR vectors.
lapic_quiet_and_drain:
    mov     rax, [rel g_smp_apic_base]
    test    rax, rax
    jz      .ret
    mov     dword [rax + APIC_REG_TPR], 0
    mov     dword [rax + APIC_REG_LVT_TIMER], APIC_LVT_MASKED | POWER_APIC_VEC_TIMER
    ; Mask LINT0 if configured as ExtINT (7) or Fixed (0); preserve NMI (4).
    mov     edx, [rax + APIC_REG_LVT_LINT0]
    mov     ecx, edx
    shr     ecx, 8
    and     ecx, 7
    cmp     ecx, 4
    je      .chk_therm
    or      edx, APIC_LVT_MASKED
    mov     [rax + APIC_REG_LVT_LINT0], edx
.chk_therm:
    or      dword [rax + APIC_REG_LVT_THERM], APIC_LVT_MASKED
    or      dword [rax + APIC_REG_LVT_PMC], APIC_LVT_MASKED
    or      dword [rax + APIC_REG_LVT_ERR], APIC_LVT_MASKED
    mov     edx, [rax + APIC_REG_LVT_TIMER]

    ; Drain up to 32 already-latched vectors in IRR/ISR now that sources are masked.
    mov     ecx, 32
.drain:
    sti
    nop
    cli
    dec     ecx
    jnz     .drain
.ret:
    ret

calibrate_apic_timer:
    push    rbx
    push    r12
    push    r13
    mov     dword [rel g_apic_ticks_fast], 0
    mov     dword [rel g_apic_ticks_deep], 0

    mov     rbx, [rel g_smp_apic_base]
    test    rbx, rbx
    jz      .out
    mov     r13, [rel g_tsc_hz]
    test    r13, r13
    jz      .out

    mov     dword [rbx + APIC_REG_LVT_TIMER], APIC_LVT_MASKED | POWER_APIC_VEC_TIMER
    mov     dword [rbx + APIC_REG_TMR_DCR], POWER_APIC_DCR_16

    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r12, rax
    mov     dword [rbx + APIC_REG_TMR_INIT], 0xFFFFFFFF

    mov     rdi, 10000
    call    pit_delay_us

    mov     ecx, [rbx + APIC_REG_TMR_CURR]
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     dword [rbx + APIC_REG_TMR_INIT], 0

    sub     rax, r12
    jz      .out
    mov     r12, rax

    mov     eax, 0xFFFFFFFF
    sub     eax, ecx
    cmp     eax, 16
    jb      .out

    mul     r13
    cmp     rdx, r12
    jae     .out
    div     r12
    mov     r13, rax                    ; calibrated apic_hz

    mov     rdi, r13
    mov     esi, POWER_POLL_FAST_US
    call    power_apic_ticks_for_us
    mov     [rel g_apic_ticks_fast], eax

    mov     rdi, r13
    mov     esi, POWER_POLL_DEEP_US
    call    power_apic_ticks_for_us
    mov     [rel g_apic_ticks_deep], eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void power_print_status(void)
; Prints concise boot diagnostic: mwait hint, HWP state, APIC ticks, IOAPICs.
; ----------------------------------------------------------------------------
power_print_status:
    mov     edi, 1
    lea     rsi, [rel msg_pwr_pfx]
    call    write_cstr
    mov     eax, [rel g_mwait_boot_hint]
    cmp     eax, POWER_MWAIT_HINT_NONE
    je      .mw_none
    mov     edi, eax
    call    write_hex64_raw
    jmp     .hwp
.mw_none:
    mov     edi, 1
    lea     rsi, [rel msg_pwr_none]
    call    write_cstr
.hwp:
    mov     edi, 1
    lea     rsi, [rel msg_pwr_hwp]
    call    write_cstr
    cmp     dword [rel g_hwp_usable], 0
    je      .hwp_off
    mov     edi, 1
    lea     rsi, [rel msg_pwr_on]
    call    write_cstr
    jmp     .apic
.hwp_off:
    mov     edi, 1
    lea     rsi, [rel msg_pwr_off]
    call    write_cstr
.apic:
    mov     edi, 1
    lea     rsi, [rel msg_pwr_apic]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_apic_ticks_fast]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_pwr_ioapic]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_masked_ioapics]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_pwr_nl]
    jmp     write_cstr

; ----------------------------------------------------------------------------
; void power_note_activity(void) — records last keystroke TSC for adaptive poll
; ----------------------------------------------------------------------------
power_note_activity:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_last_input_tsc], rax
    ret

; ----------------------------------------------------------------------------
; void power_idle_enter(void) / void power_idle_exit(void)
; ----------------------------------------------------------------------------
power_idle_enter:
    mov     edi, 1
    call    tp_set_idle
    xor     edi, edi                    ; tid = 0 (BSP)
    mov     esi, 1                      ; idle profile (400 MHz, EPP=0xFF)
    jmp     apply_core_hwp

power_idle_exit:
    xor     edi, edi
    call    tp_set_idle
    xor     edi, edi                    ; tid = 0 (BSP)
    xor     esi, esi                    ; perf profile (Highest, EPP=0x00)
    jmp     apply_core_hwp

; ----------------------------------------------------------------------------
; void power_ap_mwait(const uint32 *gen_ptr in rdi, uint32 expected_gen in esi,
;                     uint32 tid in edx)
; Applies idle HWP once on this AP, then enters deep Ring-0 monitor/mwait.
; ----------------------------------------------------------------------------
power_ap_mwait:
    cmp     edx, OS_MAX_CPUS
    jae     .do_wait
    lea     rax, [rel g_core_idle_hwp]
    cmp     byte [rax + rdx], 0
    jne     .do_wait
    push    rdi
    push    rsi
    mov     edi, edx
    mov     esi, 1
    call    apply_core_hwp
    pop     rsi
    pop     rdi
.do_wait:
    mov     eax, [rel g_mwait_worker_hint]
    cmp     eax, POWER_MWAIT_HINT_NONE
    je      .fallback_pause

    vzeroupper
    ; Counted for the power meter. The counter has a cache line to itself, so
    ; this store cannot disturb another core's monitor.
    lock inc dword [rel g_workers_asleep]
    mov     rax, rdi
    xor     ecx, ecx
    xor     edx, edx
    monitor

    cmp     dword [rdi], esi
    jne     .done

    mov     eax, [rel g_mwait_worker_hint]
    xor     ecx, ecx
    mwait
.done:
    lock dec dword [rel g_workers_asleep]
    ret
.fallback_pause:
    pause
    ret

; ----------------------------------------------------------------------------
; void power_ap_wake(uint32 tid in edi)
; Fast-path restores full-turbo HWP on an AP the first time it wakes for work.
; ----------------------------------------------------------------------------
power_ap_wake:
    cmp     edi, OS_MAX_CPUS
    jae     .ret
    lea     rax, [rel g_core_idle_hwp]
    cmp     byte [rax + rdi], 0
    je      .ret
    xor     esi, esi
    jmp     apply_core_hwp
.ret:
    ret

; ----------------------------------------------------------------------------
; void power_boot_idle_wait(void)
; Sleeps the boot core for 4 ms (within 500 ms of typing) or 16 ms (at rest).
; ----------------------------------------------------------------------------
power_boot_idle_wait:
    mov     eax, [rel g_apic_ticks_fast]
    test    eax, eax
    jz      .fallback_pause
    mov     r8, [rel g_smp_apic_base]
    test    r8, r8
    jz      .fallback_pause

    ; Choose 4 ms while typing, 16 ms after 500 ms of prompt inactivity.
    mov     rcx, [rel g_tsc_hz]
    shr     rcx, 1                      ; 0.5 s in TSC cycles
    jz      .have_ticks
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [rel g_last_input_tsc]
    cmp     rax, rcx
    mov     eax, [rel g_apic_ticks_fast]
    jb      .have_ticks
    mov     edx, [rel g_apic_ticks_deep]
    test    edx, edx
    cmovnz  eax, edx

.have_ticks:
    vzeroupper
    cli
    mov     dword [r8 + APIC_REG_TMR_DCR], POWER_APIC_DCR_16
    mov     dword [r8 + APIC_REG_LVT_TIMER], POWER_APIC_VEC_TIMER
    mov     dword [r8 + APIC_REG_TMR_INIT], eax

    cmp     dword [rel g_mwait_irq_break], 0
    je      .use_hlt
    cmp     dword [rel g_mwait_boot_hint], POWER_MWAIT_HINT_NONE
    je      .use_hlt

    lea     rax, [rel bsp_mwait_line]
    xor     ecx, ecx
    xor     edx, edx
    monitor
    mov     eax, [rel g_mwait_boot_hint]
    mov     ecx, 1
    mwait

    mov     dword [r8 + APIC_REG_TMR_INIT], 0
    mov     dword [r8 + APIC_REG_LVT_TIMER], APIC_LVT_MASKED | POWER_APIC_VEC_TIMER
    mov     eax, [r8 + APIC_REG_LVT_TIMER]
    sti
    nop
    cli
    ret

.use_hlt:
    sti
    hlt
    cli
    mov     dword [r8 + APIC_REG_TMR_INIT], 0
    mov     dword [r8 + APIC_REG_LVT_TIMER], APIC_LVT_MASKED | POWER_APIC_VEC_TIMER
    mov     eax, [r8 + APIC_REG_LVT_TIMER]
    ret

.fallback_pause:
    pause
    ret

section .rodata
msg_pwr_pfx:    db "asm-llm: power mwait ", 0
msg_pwr_none:   db "none", 0
msg_pwr_hwp:    db " hwp ", 0
msg_pwr_on:     db "on", 0
msg_pwr_off:    db "off", 0
msg_pwr_apic:   db " apic ", 0
msg_pwr_ioapic: db " ioapic ", 0
msg_pwr_nl:     db 10, 0

section .bss
alignb 64
bsp_mwait_line:     resb 64

alignb 64
g_workers_asleep:   resd 1              ; worker cores inside monitor/mwait

alignb 64
g_last_input_tsc:   resq 1
g_mwait_worker_hint: resd 1
g_mwait_boot_hint:  resd 1
g_mwait_irq_break:  resd 1
g_hwp_usable:       resd 1
g_leaf6_eax:        resd 1
g_apic_ticks_fast:  resd 1
g_apic_ticks_deep:  resd 1
g_masked_ioapics:   resd 1
fallback_ioapic:    resd 1
g_core_hwp_caps:    resd OS_MAX_CPUS
g_core_idle_hwp:    resb OS_MAX_CPUS
