; Pure CPU idle power policy helpers (zero CPUID, zero MSR, zero MMIO).
; Linked into both the bare-metal kernel and the Linux x86-64 host tests.

bits 64
default rel

%include "power_caps.inc"

section .text

global power_select_mwait_hint
global power_mwait_irq_break
global power_boot_mwait_hint
global power_hwp_supported
global power_hwp_usable
global power_hwp_with_epp
global power_hwp_pack_request
global power_apic_ticks_for_us

; uint32 power_select_mwait_hint(uint32 leaf1_ecx in edi,
;                                uint32 leaf5_ecx in esi,
;                                uint32 leaf5_edx in edx) -> eax
; Picks the deepest architectural MWAIT hint advertised in CPUID.05H:EDX
; nibbles 7..2 (0x60 C10 down to 0x10 C2), then C1E (0x01) / C1 (0x00).
power_select_mwait_hint:
    test    edi, CPUID1_ECX_MONITOR
    jz      .none
    test    esi, CPUID5_ECX_MWAIT_EXT
    jz      .c1

    mov     r8d, edx
    mov     ecx, 7
.nibble_lp:
    cmp     ecx, 2
    jb      .chk_c1e
    mov     eax, r8d
    push    rcx
    shl     ecx, 2
    shr     eax, cl
    pop     rcx
    and     eax, 0x0F
    jnz     .found_deep
    dec     ecx
    jmp     .nibble_lp

.found_deep:
    lea     eax, [rcx - 1]
    shl     eax, 4
    ret

.chk_c1e:
    mov     eax, r8d
    shr     eax, 4
    and     eax, 0x0F
    cmp     eax, 2
    jae     .c1e
.c1:
    mov     eax, POWER_MWAIT_HINT_C1
    ret
.c1e:
    mov     eax, POWER_MWAIT_HINT_C1E
    ret
.none:
    mov     eax, POWER_MWAIT_HINT_NONE
    ret

; uint32 power_mwait_irq_break(uint32 leaf1_ecx in edi,
;                              uint32 leaf5_ecx in esi) -> eax
; Returns 1 when MWAIT supports ECX[0]=1 (break on interrupt even with IF=0).
power_mwait_irq_break:
    test    edi, CPUID1_ECX_MONITOR
    jz      .no
    mov     eax, esi
    and     eax, (CPUID5_ECX_MWAIT_EXT | CPUID5_ECX_IRQ_BREAK)
    cmp     eax, (CPUID5_ECX_MWAIT_EXT | CPUID5_ECX_IRQ_BREAK)
    jne     .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; uint32 power_boot_mwait_hint(uint32 worker_hint in edi,
;                              uint32 leaf6_eax in esi) -> eax
; Without ARAT (CPUID.06H:EAX[2]), clamp timer-woken boot core to C1.
power_boot_mwait_hint:
    cmp     edi, POWER_MWAIT_HINT_NONE
    je      .none
    test    esi, CPUID6_EAX_ARAT
    jz      .c1
    mov     eax, edi
    ret
.c1:
    mov     eax, POWER_MWAIT_HINT_C1
    ret
.none:
    mov     eax, POWER_MWAIT_HINT_NONE
    ret

; uint32 power_hwp_supported(uint32 leaf6_eax in edi) -> eax
; Returns 1 when CPUID leaf 6 reports both HWP base and EPP support.
power_hwp_supported:
    mov     eax, edi
    and     eax, CPUID6_EAX_HWP_REQ_MASK
    cmp     eax, CPUID6_EAX_HWP_REQ_MASK
    jne     .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; uint32 power_hwp_usable(uint32 leaf6_eax in edi,
;                         uint64 pm_enable in rsi) -> eax
; Returns 1 when CPUID leaf 6 reports HWP + EPP and IA32_PM_ENABLE[0]=1.
power_hwp_usable:
    call    power_hwp_supported
    test    eax, eax
    jz      .no
    test    rsi, 1
    jz      .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; uint64 power_hwp_with_epp(uint64 cur_req in rdi, uint8 epp in sil) -> rax
power_hwp_with_epp:
    mov     rax, rdi
    mov     rcx, 0xFF000000
    not     rcx
    and     rax, rcx
    movzx   edx, sil
    shl     rdx, HWP_EPP_SHIFT
    or      rax, rdx
    ret

; uint64 power_hwp_pack_request(uint64 cur_req in rdi,
;                               uint32 hwp_caps in esi,
;                               uint32 leaf6_eax in edx,
;                               uint32 idle_flag in ecx) -> rax
; Builds an architectural IA32_HWP_REQUEST value for THIS logical CPU:
;   - Preserves upper bits [63:32], clearing bit 42 (Package_Control) when
;     CPUID.06H:EAX[11] (HWP_PLR) is advertised so per-core requests take effect.
;   - Idle (idle_flag != 0): Min = Lowest, Max = Lowest (400 MHz floor), Desired = 0, EPP = 0xFF.
;   - Perf (idle_flag == 0): Min = Lowest, Max = Highest (full turbo),   Desired = 0, EPP = 0x00.
;   - Falls back to preserving cur_req[23:0] + updating EPP if caps are empty/invalid.
power_hwp_pack_request:
    mov     rax, rdi
    test    edx, CPUID6_EAX_HWP_PLR
    jz      .upper_ready
    btr     rax, HWP_REQ_PKG_CTRL_BIT
.upper_ready:
    movzx   r8d, sil                    ; highest = caps[7:0]
    mov     r9d, esi
    shr     r9d, 24                     ; lowest  = caps[31:24]
    test    r9d, r9d
    jz      .fallback_epp
    cmp     r9d, r8d
    ja      .fallback_epp

    mov     r10, 0xFFFFFFFF00000000
    and     rax, r10                    ; preserve upper 32 bits, clear [31:0]
    or      rax, r9                     ; bits [7:0] = Min = lowest
    test    ecx, ecx
    jz      .perf_bounds
    shl     r9, 8
    or      rax, r9                     ; bits [15:8] = Max = lowest (idle floor)
    mov     r10, (HWP_EPP_IDLE << HWP_EPP_SHIFT)
    or      rax, r10
    ret
.perf_bounds:
    shl     r8, 8
    or      rax, r8                     ; bits [15:8] = Max = highest (full turbo)
    ret

.fallback_epp:
    mov     rdi, rax
    xor     esi, esi
    test    ecx, ecx
    jz      .do_fb
    mov     esi, HWP_EPP_IDLE
.do_fb:
    jmp     power_hwp_with_epp

; uint32 power_apic_ticks_for_us(uint64 apic_hz in rdi, uint32 us in esi) -> eax
power_apic_ticks_for_us:
    test    rdi, rdi
    jz      .zero
    mov     eax, esi
    test    eax, eax
    jz      .zero
    mul     rdi
    mov     rcx, 1000000
    cmp     rdx, rcx
    jae     .max
    div     rcx
    test    rax, rax
    jz      .one
    mov     rcx, 0xFFFFFFFF
    cmp     rax, rcx
    ja      .max
    ret
.one:
    mov     eax, 1
    ret
.max:
    mov     eax, 0xFFFFFFFF
    ret
.zero:
    xor     eax, eax
    ret
