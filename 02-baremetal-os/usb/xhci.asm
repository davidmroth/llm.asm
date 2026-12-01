; xHCI HID boot keyboard behind the input bus.
; Rings and contexts sit in an uncacheable DMA window. Every wait is bounded
; so a missing controller cannot stall the banner. One hub tier is enough for
; a keyboard that is not on the root port.

bits 64
default rel

%include "input.inc"
%include "usbdesc.inc"
%include "xhci_caps.inc"

%define DMA_DCBAA    0x0000
%define DMA_SCRPTR   0x0100
%define DMA_CMDRING  0x0400
%define DMA_EVTRING  0x0600
%define DMA_ERST     0x0A00
%define DMA_SLOTS    0x1000
%define DMA_DATA     0xD000
%define DMA_HID      0xD800
%define DMA_SCRATCH  0x10000
%define SLOT_STRIDE  0x2000
%define SLOT_IN      0x000
%define SLOT_OUT     0x900
%define SLOT_EP0     0x1200
%define SLOT_INTR    0x1400
%define SW_SLOTS     6

%define TRB_NORMAL   (1 << 10)
%define TRB_SETUP    (2 << 10)
%define TRB_DATA     (3 << 10)
%define TRB_STATUS   (4 << 10)
%define TRB_LINK     (6 << 10)
%define TRB_CH       (1 << 4)
%define TRB_IOC      (1 << 5)
%define TRB_IDT      (1 << 6)
%define TRB_ISP      (1 << 2)
%define TRB_DIR_IN   (1 << 16)
%define TRB_TRT_IN   (3 << 16)
%define CMD_ENABLE   (9 << 10)
%define CMD_ADDR     (11 << 10)
%define CMD_CONFIG   (12 << 10)
%define CMD_EVAL     (13 << 10)
%define CMD_BSR      (1 << 9)
%define EVT_TRANSFER 32
%define EVT_CMD      33

struc SwSlot
    .used:        resd 1
    .hw:          resd 1
    .root:        resd 1
    .speed:       resd 1
    .mps:         resd 1
    .ep0_idx:     resd 1
    .ep0_cyc:     resd 1
    .parent_hw:   resd 1
    .parent_port: resd 1
    .route:       resd 1
endstruc

struc XhciPriv
    .cap:       resq 1
    .op:        resq 1
    .db:        resq 1
    .rts:       resq 1
    .dma:       resq 1
    .armed_trb: resq 1
    .wait_trb:  resq 1
    .csz:       resd 1
    .ports:     resd 1
    .slots_hw:  resd 1
    .cmd_idx:   resd 1
    .cmd_cyc:   resd 1
    .evt_idx:   resd 1
    .evt_cyc:   resd 1
    .kbd_sw:    resd 1
    .kbd_dci:   resd 1
    .intr_idx:  resd 1
    .intr_cyc:  resd 1
    .req:       resb 8
    .slots:     resb SwSlot_size * SW_SLOTS
    .map:       resb Keymap_size
endstruc

section .text

global xhci_device

extern pci_find_class_from
extern pci_read_bar0
extern mmio_map_uc
extern dma_claim_uc
extern xhci_scratch_count
extern xhci_scratch_fits
extern xhci_format_note
extern pit_delay_us
extern tsc_deadline_us
extern tsc_deadline_reached
extern keymap_reset
extern keymap_feed_hid
extern keymap_take
extern usb_find_boot_kbd
extern usb_is_hub

%define XHCI_TRY_MAX 8

xhci_probe:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, [rdi + InputDevice.priv]
    lea     rax, [rel xhci_note_buf]
    mov     [rdi + InputDevice.note], rax
    mov     [rel xhci_note_cur], rax
    mov     byte [rax], 0
    mov     dword [rbx + XhciPriv.kbd_sw], -1
    mov     r12d, -1
    mov     r13d, XHCI_TRY_MAX
    xor     r14d, r14d
.next:
    test    r13d, r13d
    jz      .done
    dec     r13d
    mov     edi, 0x0C0330
    mov     esi, r12d
    call    pci_find_class_from
    cmp     eax, -1
    je      .no_more
    mov     r12d, eax
    mov     edi, eax
    call    xhci_bring_up
    push    rax
    call    xhci_commit_note
    pop     rax
    cmp     eax, XHCI_NOTE_KEY
    jne     .next
    mov     r14d, 1
    jmp     .done
.no_more:
    cmp     r12d, -1
    jne     .done
    call    xhci_note_none
.done:
    mov     eax, r14d
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; edi = packed bdf. eax = reason. rbx = priv. One controller, then the note.
xhci_bring_up:
    push    r12
    mov     r12d, edi
    call    xhci_forget_slots
    call    xhci_clear_seen
    mov     [rel xhci_seen + XhciNote.bdf], r12d
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_NOBAR
    mov     edi, r12d
    call    pci_read_bar0
    test    rax, rax
    jz      .out
    mov     [rel xhci_seen + XhciNote.bar], rax
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_NOMAP
    mov     rdi, rax
    mov     rsi, rdx
    call    mmio_map_uc
    test    rax, rax
    jz      .out
    mov     [rbx + XhciPriv.cap], rax
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_NOCAP
    call    xhci_bind_regs
    test    eax, eax
    jz      .out
    call    xhci_remember_hw
    mov     edi, [rel xhci_seen + XhciNote.scratch]
    call    xhci_scratch_fits
    test    eax, eax
    jz      .over
    call    xhci_handoff
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_RESET
    call    xhci_reset
    test    eax, eax
    jz      .out
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_NODMA
    call    dma_claim_uc
    test    rax, rax
    jz      .out
    mov     [rbx + XhciPriv.dma], rax
    call    xhci_open_ports
    jmp     .out
.over:
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_OVER
.out:
    mov     eax, [rel xhci_seen + XhciNote.reason]
    pop     r12
    ret

; eax = reason after the controller is running, or why the run failed.
xhci_open_ports:
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_RUN
    call    xhci_start
    test    eax, eax
    jz      .halt
    call    xhci_remember_ports
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_EMPTY
    call    xhci_scan_ports
    test    eax, eax
    jz      .halt
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_KEY
    mov     eax, XHCI_NOTE_KEY
    ret
.halt:
    call    xhci_halt
    mov     eax, [rel xhci_seen + XhciNote.reason]
    ret

xhci_remember_hw:
    mov     rax, [rbx + XhciPriv.cap]
    mov     edi, [rax + 8]
    call    xhci_scratch_count
    mov     [rel xhci_seen + XhciNote.scratch], eax
    jmp     xhci_remember_ports

xhci_remember_ports:
    call    xhci_connected_mask
    mov     [rel xhci_seen + XhciNote.ports], eax
    ret

; eax = CCS bitmask for the first 32 root ports.
xhci_connected_mask:
    xor     eax, eax
    xor     ecx, ecx
.next:
    cmp     ecx, [rbx + XhciPriv.ports]
    jae     .out
    cmp     ecx, 32
    jae     .out
    mov     edx, ecx
    shl     edx, 4
    mov     r8, [rbx + XhciPriv.op]
    mov     edx, [r8 + 0x400 + rdx]
    test    edx, 1
    jz      .step
    bts     eax, ecx
.step:
    inc     ecx
    jmp     .next
.out:
    ret

xhci_forget_slots:
    mov     dword [rbx + XhciPriv.kbd_sw], -1
    lea     rdi, [rbx + XhciPriv.slots]
    mov     ecx, SwSlot_size * SW_SLOTS
    xor     eax, eax
    cld
    rep     stosb
    ret

xhci_clear_seen:
    lea     rdi, [rel xhci_seen]
    mov     ecx, XhciNote_size / 8
    xor     eax, eax
    cld
    rep     stosq
    ret

xhci_note_none:
    call    xhci_clear_seen
    mov     dword [rel xhci_seen + XhciNote.bdf], -1
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_NONE
    jmp     xhci_commit_note

xhci_commit_note:
    lea     rdi, [rel xhci_seen]
    mov     rsi, [rel xhci_note_cur]
    lea     rdx, [rel xhci_note_limit]
    call    xhci_format_note
    add     [rel xhci_note_cur], rax
    ret

xhci_poll:
    push    rbx
    push    r12
    mov     rbx, [rdi + InputDevice.priv]
    lea     rdi, [rbx + XhciPriv.map]
    call    keymap_take
    cmp     eax, -1
    jne     .out
    cmp     dword [rbx + XhciPriv.kbd_sw], -1
    je      .none
    mov     r12d, 16
.drain:
    call    xhci_event_pop
    test    eax, eax
    jz      .queued
    mov     eax, [rel evt_stage + 12]
    shr     eax, 10
    and     eax, 63
    cmp     eax, EVT_TRANSFER
    jne     .next_evt
    mov     rax, [rel evt_stage]
    and     rax, ~15
    cmp     rax, [rbx + XhciPriv.armed_trb]
    jne     .next_evt
    mov     eax, [rel evt_stage + 8]
    shr     eax, 24
    cmp     eax, 6
    je      .stall
    cmp     eax, 1
    je      .hid
    cmp     eax, 13
    jne     .next_evt
.hid:
    lea     rdi, [rbx + XhciPriv.map]
    mov     rsi, [rbx + XhciPriv.dma]
    add     rsi, DMA_HID
    call    keymap_feed_hid
    call    xhci_post_interrupt
    jmp     .next_evt
.stall:
    mov     dword [rbx + XhciPriv.kbd_sw], -1
    jmp     .queued
.next_evt:
    dec     r12d
    jnz     .drain
.queued:
    lea     rdi, [rbx + XhciPriv.map]
    call    keymap_take
    jmp     .out
.none:
    mov     eax, -1
.out:
    pop     r12
    pop     rbx
    ret

xhci_bind_regs:
    mov     rax, [rbx + XhciPriv.cap]
    movzx   ecx, byte [rax]
    cmp     ecx, 0x10
    jb      .no
    cmp     ecx, 0x80
    ja      .no
    lea     rdx, [rax + rcx]
    mov     [rbx + XhciPriv.op], rdx
    mov     ecx, [rax + 0x14]
    and     ecx, ~3
    test    ecx, ecx
    jz      .no
    lea     rdx, [rax + rcx]
    mov     [rbx + XhciPriv.db], rdx
    mov     ecx, [rax + 0x18]
    and     ecx, ~0x1F
    test    ecx, ecx
    jz      .no
    lea     rdx, [rax + rcx]
    mov     [rbx + XhciPriv.rts], rdx
    mov     ecx, [rax + 0x10]
    mov     dword [rbx + XhciPriv.csz], 32
    test    ecx, 4
    jz      .params
    mov     dword [rbx + XhciPriv.csz], 64
.params:
    mov     ecx, [rax + 4]
    movzx   edx, cl
    test    edx, edx
    jz      .no
    mov     [rbx + XhciPriv.slots_hw], edx
    shr     ecx, 24
    test    ecx, ecx
    jz      .no
    cmp     ecx, 32
    jbe     .store_ports
    mov     ecx, 32
.store_ports:
    mov     [rbx + XhciPriv.ports], ecx
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; Firmware SMI keeps poking the controller unless the OS-owned bit is set.
xhci_handoff:
    push    r12
    mov     rax, [rbx + XhciPriv.cap]
    mov     ecx, [rax + 0x10]
    shr     ecx, 16
    test    ecx, ecx
    jz      .out
    lea     r12, [rax + rcx * 4]
    mov     ecx, 16
.walk:
    mov     eax, [r12]
    cmp     al, 1
    jne     .next
    or      dword [r12], (1 << 24)
    mov     edi, 1000000
    call    tsc_deadline_us
    mov     r8, rax
.wait_bios:
    mov     eax, [r12]
    test    eax, (1 << 16)
    jz      .smi
    mov     rdi, r8
    call    tsc_deadline_reached
    test    eax, eax
    jz      .wait_bios
.smi:
    mov     dword [r12 + 4], 0x0000FFFF
    jmp     .out
.next:
    mov     eax, [r12]
    shr     eax, 8
    and     eax, 0xFF
    test    eax, eax
    jz      .out
    lea     r12, [r12 + rax * 4]
    dec     ecx
    jnz     .walk
.out:
    pop     r12
    ret

xhci_halt:
    xor     esi, esi
    call    xhci_op_read
    test    eax, 1
    jz      .wait
    and     eax, ~1
    mov     edx, eax
    xor     esi, esi
    call    xhci_op_write
.wait:
    mov     rdi, [rbx + XhciPriv.op]
    add     rdi, 4
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 200000
    jmp     xhci_wait_bits

xhci_reset:
    call    xhci_halt
    test    eax, eax
    jz      .no
    mov     edx, 2
    xor     esi, esi
    call    xhci_op_write
    mov     rdi, [rbx + XhciPriv.op]
    mov     esi, 2
    xor     edx, edx
    mov     ecx, 500000
    call    xhci_wait_bits
    test    eax, eax
    jz      .no
    mov     rdi, [rbx + XhciPriv.op]
    add     rdi, 4
    mov     esi, (1 << 11)
    xor     edx, edx
    mov     ecx, 500000
    jmp     xhci_wait_bits
.no:
    xor     eax, eax
    ret

xhci_start:
    push    r12
    mov     rax, [rbx + XhciPriv.op]
    mov     eax, [rax + 8]
    test    eax, 1
    jz      .no
    mov     rax, [rbx + XhciPriv.cap]
    mov     edi, [rax + 8]
    call    xhci_scratch_count
    mov     r12d, eax
    mov     edi, eax
    call    xhci_scratch_fits
    test    eax, eax
    jz      .no
    mov     rdi, [rbx + XhciPriv.dma]
    mov     esi, 0xE000
    call    xhci_zero
    call    xhci_publish_scratch
    mov     rax, [rbx + XhciPriv.dma]
    lea     rdx, [rax + DMA_EVTRING]
    mov     [rax + DMA_ERST], rdx
    mov     dword [rax + DMA_ERST + 8], 64
    mov     dword [rax + DMA_ERST + 12], 0
    mov     rcx, [rbx + XhciPriv.rts]
    mov     dword [rcx + 0x28], 1
    lea     rdx, [rax + DMA_ERST]
    mov     [rcx + 0x30], rdx
    lea     rdx, [rax + DMA_EVTRING]
    mov     [rcx + 0x38], rdx
    lea     rdx, [rax + DMA_CMDRING]
    or      rdx, 1
    mov     rcx, [rbx + XhciPriv.op]
    mov     [rcx + 0x18], rdx
    mov     [rcx + 0x30], rax
    mov     eax, [rbx + XhciPriv.slots_hw]
    cmp     eax, 16
    jbe     .slots
    mov     eax, 16
.slots:
    mov     [rbx + XhciPriv.slots_hw], eax
    mov     [rcx + 0x38], eax
    xor     eax, eax
    mov     [rbx + XhciPriv.cmd_idx], eax
    mov     [rbx + XhciPriv.evt_idx], eax
    mov     dword [rbx + XhciPriv.cmd_cyc], 1
    mov     dword [rbx + XhciPriv.evt_cyc], 1
    mfence
    mov     edx, 1
    xor     esi, esi
    call    xhci_op_write
    mov     rdi, [rbx + XhciPriv.op]
    add     rdi, 4
    mov     esi, 1
    xor     edx, edx
    mov     ecx, 200000
    call    xhci_wait_bits
    test    eax, eax
    jz      .no
    call    xhci_power_ports
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r12
    ret

; ecx = scratchpad page count. r12d holds it.
xhci_publish_scratch:
    test    r12d, r12d
    jz      .none
    mov     rax, [rbx + XhciPriv.dma]
    lea     r10, [rax + DMA_SCRPTR]
    mov     [rax + DMA_DCBAA], r10
    lea     rdx, [rax + DMA_SCRATCH]
    xor     ecx, ecx
.fill:
    cmp     ecx, r12d
    jae     .done
    mov     eax, ecx
    shl     rax, 12
    add     rax, rdx
    mov     r8, [rbx + XhciPriv.dma]
    mov     [r8 + DMA_SCRPTR + rcx * 8], rax
    inc     ecx
    jmp     .fill
.none:
    mov     rax, [rbx + XhciPriv.dma]
    mov     qword [rax + DMA_DCBAA], 0
.done:
    ret

xhci_power_ports:
    xor     ecx, ecx
.loop:
    cmp     ecx, [rbx + XhciPriv.ports]
    jae     .delay
    mov     eax, ecx
    shl     eax, 4
    mov     rdx, [rbx + XhciPriv.op]
    lea     rdx, [rdx + 0x400 + rax]
    mov     eax, [rdx]
    and     eax, ~0x00FE0000
    or      eax, (1 << 9)
    mov     [rdx], eax
    inc     ecx
    jmp     .loop
.delay:
    mov     edi, 50000
    jmp     pit_delay_us

xhci_scan_ports:
    push    r12
    push    r13
    push    r15
    xor     r15d, r15d
.port:
    cmp     r15d, [rbx + XhciPriv.ports]
    jae     .no
    mov     edi, r15d
    call    xhci_reset_port
    test    eax, eax
    jz      .next
    mov     r13d, eax
    call    xhci_alloc_sw
    cmp     eax, -1
    je      .no
    mov     r12d, eax
    mov     edi, r12d
    call    xhci_sw_ptr
    lea     edx, [r15 + 1]
    mov     [rax + SwSlot.root], edx
    mov     [rax + SwSlot.speed], r13d
    mov     dword [rax + SwSlot.route], 0
    mov     dword [rax + SwSlot.parent_hw], 0
    mov     dword [rax + SwSlot.parent_port], 0
    mov     edi, r12d
    call    xhci_open
    test    eax, eax
    jz      .next
    mov     edi, r12d
    mov     esi, 1
    call    xhci_classify
    test    eax, eax
    jnz     .out
.next:
    inc     r15d
    jmp     .port
.no:
    xor     eax, eax
.out:
    pop     r15
    pop     r13
    pop     r12
    ret

; edi = 0-based port. eax = speed 1..4, or 0 when nothing is there.
xhci_reset_port:
    push    r12
    push    r13
    mov     eax, edi
    shl     eax, 4
    mov     r12, [rbx + XhciPriv.op]
    lea     r12, [r12 + 0x400 + rax]
    mov     eax, [r12]
    test    eax, 1
    jz      .no
    and     eax, ~0x00FE0012
    or      eax, (1 << 9) | (1 << 4)
    mov     [r12], eax
    mov     edi, 200000
    call    tsc_deadline_us
    mov     r13, rax
.wait:
    mov     eax, [r12]
    test    eax, (1 << 1)
    jnz     .up
    mov     rdi, r13
    call    tsc_deadline_reached
    test    eax, eax
    jz      .wait
    mov     eax, [r12]
    and     eax, ~0x00FE0012
    or      eax, (1 << 9) | (1 << 31)
    mov     [r12], eax
    mov     edi, 200000
    call    tsc_deadline_us
    mov     r13, rax
.warm:
    mov     eax, [r12]
    test    eax, (1 << 1)
    jnz     .up
    mov     rdi, r13
    call    tsc_deadline_reached
    test    eax, eax
    jz      .warm
    jmp     .no
.up:
    mov     eax, [r12]
    and     eax, ~0x00FE0012
    or      eax, (1 << 9) | (1 << 21)
    mov     [r12], eax
    mov     eax, [r12]
    shr     eax, 10
    and     eax, 15
    test    eax, eax
    jnz     .out
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    ret

xhci_alloc_sw:
    push    r12
    xor     r12d, r12d
.find:
    cmp     r12d, SW_SLOTS
    jae     .no
    mov     edi, r12d
    call    xhci_sw_ptr
    cmp     dword [rax + SwSlot.used], 0
    je      .take
    inc     r12d
    jmp     .find
.take:
    mov     dword [rax + SwSlot.used], 1
    mov     dword [rax + SwSlot.ep0_idx], 0
    mov     dword [rax + SwSlot.ep0_cyc], 1
    mov     edi, r12d
    call    xhci_slot_dma
    mov     rdi, rax
    mov     esi, SLOT_STRIDE
    call    xhci_zero
    mov     eax, r12d
    jmp     .out
.no:
    mov     eax, -1
.out:
    pop     r12
    ret

; edi = software slot. Speed, route, and parent fields are already filled.
; A non-SuperSpeed endpoint uses 8-byte packets, which every full- and
; low-speed keyboard accepts. eax = 1 when the device has an address.
xhci_open:
    push    r12
    push    r13
    mov     r12d, edi
    xor     edi, edi
    xor     esi, esi
    mov     edx, CMD_ENABLE
    xor     ecx, ecx
    call    xhci_command
    test    eax, eax
    jz      .no
    test    edx, edx
    jz      .no
    cmp     edx, 31
    ja      .no
    mov     r13d, edx
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     [rax + SwSlot.hw], r13d
    mov     ecx, 8
    cmp     dword [rax + SwSlot.speed], 4
    jne     .mps
    mov     ecx, 512
.mps:
    mov     [rax + SwSlot.mps], ecx
    mov     edi, r12d
    call    xhci_slot_dma
    mov     r8, rax
    mov     rcx, [rbx + XhciPriv.dma]
    mov     eax, r13d
    lea     rdx, [r8 + SLOT_OUT]
    mov     [rcx + rax * 8], rdx
    mov     edi, r12d
    call    xhci_fill_input
    mov     edi, r12d
    call    xhci_address
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    ret

xhci_classify:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13d, esi
    mov     dil, 0x80
    mov     sil, 6
    mov     dx, 0x0100
    xor     r8d, r8d
    mov     r9w, 18
    call    xhci_in
    test    eax, eax
    jz      .no
    mov     rax, [rbx + XhciPriv.dma]
    movzx   r14d, byte [rax + DMA_DATA + 4]
    mov     dil, 0x80
    mov     sil, 6
    mov     dx, 0x0200
    xor     r8d, r8d
    mov     r9w, 9
    call    xhci_in
    test    eax, eax
    jz      .no
    mov     rax, [rbx + XhciPriv.dma]
    movzx   eax, word [rax + DMA_DATA + 2]
    cmp     eax, 9
    jb      .no
    cmp     eax, 512
    jbe     .len
    mov     eax, 512
.len:
    mov     r15d, eax
    mov     dil, 0x80
    mov     sil, 6
    mov     dx, 0x0200
    xor     r8d, r8d
    mov     r9w, r15w
    call    xhci_in
    test    eax, eax
    jz      .no
    mov     rdi, [rbx + XhciPriv.dma]
    add     rdi, DMA_DATA
    mov     esi, r15d
    lea     rdx, [rel kbd_info]
    call    usb_find_boot_kbd
    test    eax, eax
    jz      .hub
    mov     edi, r12d
    call    xhci_make_keyboard
    jmp     .out
.hub:
    test    r13d, r13d
    jz      .no
    mov     rdi, [rbx + XhciPriv.dma]
    add     rdi, DMA_DATA
    mov     esi, r15d
    mov     edx, r14d
    call    usb_is_hub
    test    eax, eax
    jz      .no
    mov     edi, r12d
    call    xhci_service_hub
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

xhci_make_keyboard:
    push    r12
    push    r13
    mov     r12d, edi
    movzx   edx, byte [rel kbd_info + BootKbd.config]
    mov     dil, 0x00
    mov     sil, 9
    xor     r8d, r8d
    xor     r9d, r9d
    call    xhci_nodata
    test    eax, eax
    jz      .no
    movzx   r8d, byte [rel kbd_info + BootKbd.interface]
    mov     dil, 0x21
    mov     sil, 0x0B
    xor     edx, edx
    xor     r9d, r9d
    call    xhci_nodata
    test    eax, eax
    jz      .no
    movzx   r8d, byte [rel kbd_info + BootKbd.interface]
    mov     dil, 0x21
    mov     sil, 0x0A
    xor     edx, edx
    xor     r9d, r9d
    call    xhci_nodata
    movzx   eax, byte [rel kbd_info + BootKbd.ep]
    and     eax, 15
    shl     eax, 1
    inc     eax
    mov     r13d, eax
    movzx   edi, byte [rel kbd_info + BootKbd.interval]
    mov     esi, r12d
    call    xhci_slot_speed
    mov     esi, eax
    call    xhci_interval
    mov     esi, eax
    movzx   edx, word [rel kbd_info + BootKbd.mps]
    test    edx, edx
    jnz     .mps
    mov     edx, 8
.mps:
    mov     edi, r13d
    call    xhci_config_ep
    test    eax, eax
    jz      .no
    mov     dword [rbx + XhciPriv.intr_idx], 0
    mov     dword [rbx + XhciPriv.intr_cyc], 1
    mov     [rbx + XhciPriv.kbd_sw], r12d
    mov     [rbx + XhciPriv.kbd_dci], r13d
    lea     rdi, [rbx + XhciPriv.map]
    call    keymap_reset
    call    xhci_post_interrupt
    mov     eax, 1
    jmp     .out
.no:
    mov     dword [rbx + XhciPriv.kbd_sw], -1
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    ret

; esi = software slot. eax = speed.
xhci_slot_speed:
    push    rdi
    mov     edi, esi
    call    xhci_sw_ptr
    mov     eax, [rax + SwSlot.speed]
    pop     rdi
    ret

xhci_service_hub:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     rax, [rbx + XhciPriv.dma]
    movzx   edx, byte [rax + DMA_DATA + 5]
    mov     dil, 0x00
    mov     sil, 9
    xor     r8d, r8d
    xor     r9d, r9d
    call    xhci_nodata
    test    eax, eax
    jz      .no
    mov     dil, 0xA0
    mov     sil, 6
    mov     dx, 0x2900
    xor     r8d, r8d
    mov     r9w, 8
    call    xhci_in
    test    eax, eax
    jz      .no
    mov     rax, [rbx + XhciPriv.dma]
    movzx   r14d, byte [rax + DMA_DATA + 2]
    movzx   r15d, byte [rax + DMA_DATA + 5]
    test    r14d, r14d
    jz      .no
    cmp     r14d, 8
    jbe     .ports
    mov     r14d, 8
.ports:
    mov     edi, r14d
    call    xhci_mark_hub
    test    eax, eax
    jz      .no
    xor     r13d, r13d
.power:
    inc     r13d
    cmp     r13d, r14d
    ja      .powered
    mov     dil, 0x23
    mov     sil, 3
    mov     dx, 8
    mov     r8d, r13d
    xor     r9d, r9d
    call    xhci_nodata
    jmp     .power
.powered:
    imul    eax, r15d, 2000
    test    eax, eax
    jnz     .delay_us
    mov     eax, 20000
.delay_us:
    cmp     eax, 200000
    jbe     .delay
    mov     eax, 200000
.delay:
    mov     edi, eax
    call    pit_delay_us
    xor     r13d, r13d
.child:
    inc     r13d
    cmp     r13d, r14d
    ja      .no
    mov     dil, 0xA3
    xor     esi, esi
    xor     edx, edx
    mov     r8d, r13d
    mov     r9w, 4
    call    xhci_in
    test    eax, eax
    jz      .child
    mov     rax, [rbx + XhciPriv.dma]
    movzx   eax, word [rax + DMA_DATA]
    test    eax, 1
    jz      .child
    mov     dil, 0x23
    mov     sil, 3
    mov     dx, 4
    mov     r8d, r13d
    xor     r9d, r9d
    call    xhci_nodata
    test    eax, eax
    jz      .child
    call    xhci_hub_reset_wait
    test    eax, eax
    jz      .child
    call    xhci_open_child
    test    eax, eax
    jz      .child
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; r13d = hub port. eax = 1 when the port is enabled.
xhci_hub_reset_wait:
    push    r14
    mov     r14d, 10
.poll:
    mov     edi, 10000
    call    pit_delay_us
    mov     dil, 0xA3
    xor     esi, esi
    xor     edx, edx
    mov     r8d, r13d
    mov     r9w, 4
    call    xhci_in
    test    eax, eax
    jz      .no
    mov     rax, [rbx + XhciPriv.dma]
    movzx   eax, word [rax + DMA_DATA]
    test    eax, (1 << 4)
    jz      .settled
    dec     r14d
    jnz     .poll
    jmp     .no
.settled:
    test    eax, (1 << 1)
    jz      .no
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r14
    ret

xhci_open_child:
    push    r12
    push    r13
    mov     rax, [rbx + XhciPriv.dma]
    movzx   eax, word [rax + DMA_DATA]
    mov     r13d, 1
    test    eax, (1 << 9)
    jz      .not_low
    mov     r13d, 2
    jmp     .speed
.not_low:
    test    eax, (1 << 10)
    jz      .speed
    mov     r13d, 3
.speed:
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     r8d, [rax + SwSlot.hw]
    mov     r9d, [rax + SwSlot.root]
    push    r8
    push    r9
    call    xhci_alloc_sw
    pop     r9
    pop     r8
    cmp     eax, -1
    je      .no
    mov     edi, eax
    call    xhci_sw_ptr
    mov     [rax + SwSlot.speed], r13d
    mov     [rax + SwSlot.root], r9d
    mov     [rax + SwSlot.parent_hw], r8d
    mov     edx, [rsp]
    mov     [rax + SwSlot.parent_port], edx
    mov     ecx, edx
    and     ecx, 15
    mov     [rax + SwSlot.route], ecx
    mov     r13d, edi
    mov     edi, r13d
    call    xhci_open
    test    eax, eax
    jz      .no
    mov     edi, r13d
    xor     esi, esi
    call    xhci_classify
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    ret

; edi = port count
xhci_mark_hub:
    push    r12
    push    r13
    mov     r13d, edi
    mov     edi, r12d
    call    xhci_slot_dma
    mov     r8, rax
    mov     eax, [rbx + XhciPriv.csz]
    lea     rdi, [r8 + SLOT_IN]
    mov     esi, eax
    imul    esi, 33
    call    xhci_zero
    mov     rdi, r8
    add     rdi, SLOT_OUT
    mov     rsi, r8
    add     rsi, SLOT_IN
    mov     eax, [rbx + XhciPriv.csz]
    add     rsi, rax
    mov     ecx, 4
.copy:
    mov     rax, [rdi]
    mov     [rsi], rax
    add     rdi, 8
    add     rsi, 8
    dec     ecx
    jnz     .copy
    mov     eax, [rbx + XhciPriv.csz]
    lea     rsi, [r8 + SLOT_IN + rax]
    mov     eax, [rsi]
    or      eax, (1 << 26)
    mov     [rsi], eax
    mov     eax, [rsi + 4]
    and     eax, 0x00FFFFFF
    mov     edx, r13d
    shl     edx, 24
    or      eax, edx
    mov     [rsi + 4], eax
    mov     eax, [rbx + XhciPriv.csz]
    lea     rsi, [r8 + SLOT_IN]
    mov     dword [rsi], 0
    mov     dword [rsi + 4], 1
    mov     edi, r12d
    call    xhci_evaluate
    pop     r13
    pop     r12
    ret

; r12 = software slot, edi = DCI, esi = interval, edx = max packet.
xhci_config_ep:
    push    r13
    push    r14
    push    r15
    mov     r13d, edi
    mov     r14d, esi
    mov     r15d, edx
    mov     edi, r12d
    call    xhci_slot_dma
    mov     r8, rax
    mov     eax, [rbx + XhciPriv.csz]
    lea     rdi, [r8 + SLOT_IN]
    mov     esi, eax
    imul    esi, 33
    call    xhci_zero
    lea     rdi, [r8 + SLOT_OUT]
    mov     eax, [rbx + XhciPriv.csz]
    lea     rsi, [r8 + SLOT_IN]
    add     rsi, rax
    mov     ecx, 4
.copy:
    mov     rax, [rdi]
    mov     [rsi], rax
    add     rdi, 8
    add     rsi, 8
    dec     ecx
    jnz     .copy
    sub     rsi, 32
    mov     eax, [rsi]
    and     eax, 0x07FFFFFF
    mov     edx, r13d
    shl     edx, 27
    or      eax, edx
    mov     [rsi], eax
    mov     eax, [rbx + XhciPriv.csz]
    mov     edx, r13d
    inc     edx
    imul    eax, edx
    lea     rdi, [r8 + SLOT_IN + rax]
    mov     eax, r14d
    shl     eax, 16
    mov     [rdi], eax
    mov     eax, r15d
    shl     eax, 16
    or      eax, (3 << 1) | (7 << 3)
    mov     [rdi + 4], eax
    lea     rax, [r8 + SLOT_INTR]
    or      rax, 1
    mov     [rdi + 8], rax
    mov     eax, r15d
    shl     eax, 16
    or      eax, 8
    mov     [rdi + 16], eax
    mov     eax, 1
    mov     ecx, r13d
    shl     eax, cl
    or      eax, 1
    mov     rdx, r8
    add     rdx, SLOT_IN
    mov     [rdx + 4], eax
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     r15d, [rax + SwSlot.hw]
    mov     edi, r12d
    call    xhci_slot_dma
    add     rax, SLOT_IN
    mov     rdi, rax
    xor     esi, esi
    mov     edx, CMD_CONFIG
    mov     ecx, r15d
    call    xhci_command
    pop     r15
    pop     r14
    pop     r13
    ret

xhci_post_interrupt:
    mov     rax, [rbx + XhciPriv.dma]
    add     rax, DMA_HID
    mov     [rel trb_stage], rax
    mov     dword [rel trb_stage + 8], 8
    mov     dword [rel trb_stage + 12], TRB_NORMAL | TRB_IOC | TRB_ISP
    mov     edi, [rbx + XhciPriv.kbd_sw]
    call    xhci_slot_dma
    add     rax, SLOT_INTR
    mov     rdi, rax
    lea     rsi, [rbx + XhciPriv.intr_idx]
    lea     rdx, [rbx + XhciPriv.intr_cyc]
    call    xhci_ring_emit
    mov     [rbx + XhciPriv.armed_trb], rax
    mfence
    mov     edi, [rbx + XhciPriv.kbd_sw]
    call    xhci_sw_ptr
    mov     esi, [rax + SwSlot.hw]
    mov     edx, [rbx + XhciPriv.kbd_dci]
    jmp     xhci_doorbell

; edi = bInterval, esi = speed. eax = xHCI interval field.
xhci_interval:
    cmp     esi, 3
    jae     .high
    mov     eax, edi
    cmp     eax, 1
    jae     .fs
    mov     eax, 10
.fs:
    cmp     eax, 255
    jbe     .fs_cap
    mov     eax, 255
.fs_cap:
    shl     eax, 3
    bsr     eax, eax
    cmp     eax, 3
    jae     .fs_min
    mov     eax, 3
.fs_min:
    cmp     eax, 10
    jbe     .done
    mov     eax, 10
    ret
.high:
    mov     eax, edi
    cmp     eax, 1
    jae     .hs
    mov     eax, 1
.hs:
    cmp     eax, 16
    jbe     .hs_cap
    mov     eax, 16
.hs_cap:
    dec     eax
.done:
    ret

xhci_fill_input:
    push    r12
    push    r13
    mov     r12d, edi
    call    xhci_slot_dma
    mov     r13, rax
    lea     rdi, [r13 + SLOT_IN]
    mov     esi, [rbx + XhciPriv.csz]
    imul    esi, 33
    call    xhci_zero
    mov     eax, [rbx + XhciPriv.csz]
    lea     rdi, [r13 + SLOT_IN + rax]
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     edx, [rax + SwSlot.route]
    mov     ecx, [rax + SwSlot.speed]
    shl     ecx, 20
    or      edx, ecx
    or      edx, (1 << 27)
    mov     ecx, [rbx + XhciPriv.csz]
    lea     r8, [r13 + SLOT_IN + rcx]
    mov     [r8], edx
    mov     edx, [rax + SwSlot.root]
    shl     edx, 16
    mov     [r8 + 4], edx
    mov     edx, [rax + SwSlot.parent_hw]
    mov     ecx, [rax + SwSlot.parent_port]
    shl     ecx, 8
    or      edx, ecx
    mov     [r8 + 8], edx
    mov     ecx, [rbx + XhciPriv.csz]
    shl     ecx, 1
    lea     r8, [r13 + SLOT_IN + rcx]
    mov     edx, [rax + SwSlot.mps]
    shl     edx, 16
    or      edx, (3 << 1) | (4 << 3)
    mov     [r8 + 4], edx
    lea     rdx, [r13 + SLOT_EP0]
    or      rdx, 1
    mov     [r8 + 8], rdx
    mov     dword [r8 + 16], 8
    mov     rdx, r13
    add     rdx, SLOT_IN
    mov     dword [rdx + 4], 3
    pop     r13
    pop     r12
    ret

; edi = software slot. Sends Address Device with the input context.
xhci_address:
    push    r12
    mov     r12d, edi
    call    xhci_slot_dma
    add     rax, SLOT_IN
    mov     r8, rax
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     ecx, [rax + SwSlot.hw]
    mov     rdi, r8
    xor     esi, esi
    mov     edx, CMD_ADDR
    call    xhci_command
    pop     r12
    ret

xhci_evaluate:
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     ecx, [rax + SwSlot.hw]
    mov     edi, r12d
    call    xhci_slot_dma
    add     rax, SLOT_IN
    mov     rdi, rax
    xor     esi, esi
    mov     edx, CMD_EVAL
    jmp     xhci_command

; dil, sil, dx, r8w, r9w are the setup packet. r12d is the software slot.
xhci_in:
    call    xhci_setup5
    mov     edi, r12d
    mov     esi, 1
    mov     rdx, [rbx + XhciPriv.dma]
    add     rdx, DMA_DATA
    movzx   ecx, r9w
    jmp     xhci_control

xhci_nodata:
    call    xhci_setup5
    mov     edi, r12d
    xor     esi, esi
    xor     ecx, ecx
    jmp     xhci_control

xhci_setup5:
    mov     [rbx + XhciPriv.req], dil
    mov     [rbx + XhciPriv.req + 1], sil
    mov     [rbx + XhciPriv.req + 2], dx
    mov     [rbx + XhciPriv.req + 4], r8w
    mov     [rbx + XhciPriv.req + 6], r9w
    ret

; edi = software slot, esi = 1 for IN, rdx = buffer, ecx = length.
xhci_control:
    push    r12
    push    r13
    push    r15
    mov     r12d, edi
    mov     r13d, esi
    mov     r15, rdx
    mov     r8d, ecx
    mov     rax, [rbx + XhciPriv.req]
    mov     [rel trb_stage], rax
    mov     dword [rel trb_stage + 8], 8
    mov     eax, TRB_SETUP | TRB_IDT | TRB_CH
    test    r13d, r13d
    jz      .setup_ctrl
    or      eax, TRB_TRT_IN
.setup_ctrl:
    mov     [rel trb_stage + 12], eax
    call    xhci_ep0_emit
    test    r13d, r13d
    jz      .status
    test    r8d, r8d
    jz      .status
    mov     rax, r15
    mov     [rel trb_stage], rax
    mov     [rel trb_stage + 8], r8d
    mov     dword [rel trb_stage + 12], TRB_DATA | TRB_CH | TRB_ISP | TRB_DIR_IN
    call    xhci_ep0_emit
.status:
    xor     eax, eax
    mov     [rel trb_stage], rax
    mov     dword [rel trb_stage + 8], 0
    mov     eax, TRB_STATUS | TRB_IOC
    test    r13d, r13d
    jnz     .status_dir
    or      eax, TRB_DIR_IN
.status_dir:
    mov     [rel trb_stage + 12], eax
    call    xhci_ep0_emit
    mov     [rbx + XhciPriv.wait_trb], rax
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     esi, [rax + SwSlot.hw]
    mov     edx, 1
    call    xhci_doorbell
    call    xhci_wait_transfer
    pop     r15
    pop     r13
    pop     r12
    ret

xhci_ep0_emit:
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     r9, rax
    mov     edi, r12d
    call    xhci_slot_dma
    add     rax, SLOT_EP0
    mov     rdi, rax
    lea     rsi, [r9 + SwSlot.ep0_idx]
    lea     rdx, [r9 + SwSlot.ep0_cyc]
    jmp     xhci_ring_emit

; rdi = input context, esi = status, edx = control, ecx = hardware slot.
xhci_command:
    push    r12
    push    r13
    mov     [rel trb_stage], rdi
    mov     [rel trb_stage + 8], esi
    mov     eax, ecx
    shl     eax, 24
    or      eax, edx
    mov     [rel trb_stage + 12], eax
    mov     rdi, [rbx + XhciPriv.dma]
    add     rdi, DMA_CMDRING
    lea     rsi, [rbx + XhciPriv.cmd_idx]
    lea     rdx, [rbx + XhciPriv.cmd_cyc]
    call    xhci_ring_emit
    mfence
    xor     esi, esi
    xor     edx, edx
    call    xhci_doorbell
    call    xhci_wait_cmd
    mov     edx, r13d
    pop     r13
    pop     r12
    ret

xhci_wait_cmd:
    push    r12
    mov     edi, 250000
    call    tsc_deadline_us
    mov     r12, rax
    xor     r13d, r13d
.wait:
    mov     rdi, r12
    call    tsc_deadline_reached
    test    eax, eax
    jnz     .no
    call    xhci_event_pop
    test    eax, eax
    jz      .pause
    mov     eax, [rel evt_stage + 12]
    shr     eax, 10
    and     eax, 63
    cmp     eax, EVT_CMD
    jne     .wait
    mov     eax, [rel evt_stage + 8]
    shr     eax, 24
    cmp     eax, 1
    jne     .no
    mov     eax, [rel evt_stage + 12]
    shr     eax, 24
    mov     r13d, eax
    mov     eax, 1
    jmp     .out
.pause:
    pause
    jmp     .wait
.no:
    xor     eax, eax
    xor     r13d, r13d
.out:
    pop     r12
    ret

xhci_wait_transfer:
    push    r12
    mov     edi, 250000
    call    tsc_deadline_us
    mov     r12, rax
.wait:
    mov     rdi, r12
    call    tsc_deadline_reached
    test    eax, eax
    jnz     .no
    call    xhci_event_pop
    test    eax, eax
    jz      .pause
    mov     eax, [rel evt_stage + 12]
    shr     eax, 10
    and     eax, 63
    cmp     eax, EVT_TRANSFER
    jne     .wait
    mov     rax, [rel evt_stage]
    and     rax, ~15
    cmp     rax, [rbx + XhciPriv.wait_trb]
    jne     .wait
    mov     eax, [rel evt_stage + 8]
    shr     eax, 24
    cmp     eax, 1
    je      .yes
    cmp     eax, 13
    je      .yes
    jmp     .no
.pause:
    pause
    jmp     .wait
.yes:
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r12
    ret

xhci_event_pop:
    mov     eax, [rbx + XhciPriv.evt_idx]
    mov     r8, [rbx + XhciPriv.dma]
    add     r8, DMA_EVTRING
    mov     r9, rax
    shl     r9, 4
    add     r8, r9
    mov     eax, [r8 + 12]
    and     eax, 1
    cmp     eax, [rbx + XhciPriv.evt_cyc]
    jne     .empty
    mov     r10, [r8]
    mov     [rel evt_stage], r10
    mov     r10, [r8 + 8]
    mov     [rel evt_stage + 8], r10
    mov     eax, [rbx + XhciPriv.evt_idx]
    inc     eax
    cmp     eax, 64
    jb      .store
    xor     eax, eax
    xor     dword [rbx + XhciPriv.evt_cyc], 1
.store:
    mov     [rbx + XhciPriv.evt_idx], eax
    mov     r9, [rbx + XhciPriv.dma]
    add     r9, DMA_EVTRING
    mov     r10d, eax
    shl     r10, 4
    add     r9, r10
    or      r9, 8
    mov     r11, [rbx + XhciPriv.rts]
    mov     [r11 + 0x38], r9
    mov     eax, 1
    ret
.empty:
    xor     eax, eax
    ret

; rdi = ring, rsi = index pointer, rdx = cycle pointer. rax = written TRB.
xhci_ring_emit:
    mov     ecx, [rsi]
    cmp     ecx, 15
    jb      .place
    mov     r8d, [rdx]
    lea     r9, [rdi + 240]
    mov     [r9], rdi
    mov     qword [r9 + 8], 0
    and     r8d, 1
    or      r8d, (1 << 1) | TRB_LINK
    mov     [r9 + 12], r8d
    xor     dword [rdx], 1
    xor     ecx, ecx
.place:
    mov     r8d, [rdx]
    and     r8d, 1
    mov     eax, [rel trb_stage + 12]
    and     eax, ~1
    or      eax, r8d
    mov     [rel trb_stage + 12], eax
    mov     r9, rcx
    shl     r9, 4
    add     r9, rdi
    mov     r10, [rel trb_stage]
    mov     [r9], r10
    mov     r10, [rel trb_stage + 8]
    mov     [r9 + 8], r10
    inc     ecx
    mov     [rsi], ecx
    mov     rax, r9
    ret

xhci_doorbell:
    mov     rax, [rbx + XhciPriv.db]
    mov     [rax + rsi * 4], edx
    mfence
    ret

; esi = offset. eax = value.
xhci_op_read:
    mov     rax, [rbx + XhciPriv.op]
    mov     eax, [rax + rsi]
    ret

; esi = offset, edx = value.
xhci_op_write:
    mov     rax, [rbx + XhciPriv.op]
    mov     [rax + rsi], edx
    ret

; rdi = address, esi = mask, edx = expected, ecx = timeout microseconds.
xhci_wait_bits:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13d, edx
    mov     edi, ecx
    call    tsc_deadline_us
    mov     r14, rax
.spin:
    mov     eax, [rbx]
    and     eax, r12d
    cmp     eax, r13d
    je      .yes
    mov     rdi, r14
    call    tsc_deadline_reached
    test    eax, eax
    jz      .spin
    xor     eax, eax
    jmp     .out
.yes:
    mov     eax, 1
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; edi = software slot. rax = SwSlot*
xhci_sw_ptr:
    imul    eax, edi, SwSlot_size
    lea     rax, [rbx + XhciPriv.slots + rax]
    ret

; edi = software slot. rax = DMA base of that slot.
xhci_slot_dma:
    mov     eax, edi
    shl     rax, 13
    add     rax, [rbx + XhciPriv.dma]
    add     rax, DMA_SLOTS
    ret

; rdi = destination, esi = byte count, multiple of 8.
xhci_zero:
    cld
    mov     ecx, esi
    shr     ecx, 3
    xor     eax, eax
    rep     stosq
    ret

section .data
align 8
xhci_ops:
    dq xhci_probe
    dq xhci_poll

xhci_name:
    db "usb", 0

align 8
xhci_device:
    dq xhci_ops
    dq xhci_name
    db 0
    db INPUT_F_KEYBOARD
    times 6 db 0
    dq xhci_priv
    dq 0

section .bss
alignb 8
xhci_priv:
    resb XhciPriv_size

xhci_note_buf:
    resb 768
xhci_note_limit:

xhci_note_cur:
    resq 1

xhci_seen:
    resb XhciNote_size

alignb 16
trb_stage:  resb 16
evt_stage:  resb 16
kbd_info:   resb BootKbd_size
