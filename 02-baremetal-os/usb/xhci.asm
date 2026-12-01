; xHCI HID keyboard driver behind the input bus.
;
; Supports:
;   - Multiple active xHCI controllers simultaneously (e.g. CPU TCSS + PCH xHCI)
;   - Multiple simultaneous HID keyboards per controller (24 device slots)
;   - Low-Speed, Full-Speed (8-byte GET_DESCRIPTOR + Evaluate Context for MPS 16/32/64),
;     High-Speed (MPS 64), and SuperSpeed/SuperSpeedPlus (MPS 512)
;   - Multi-tier USB 2.0 & USB 3.0 hubs (Configure Endpoint Hub=1 + TT inheritance)
;   - Full 10-bit scratchpad range (0..1023 pages) in a 6 MiB UC DMA window

bits 64
default rel

%include "input.inc"
%include "usbdesc.inc"
%include "xhci_caps.inc"

%define DMA_DCBAA      0x0000
%define DMA_CMDRING    0x0800
%define DMA_EVTRING    0x0C00
%define DMA_ERST       0x1000
%define DMA_DATA       0x1800
%define DMA_SLOTS      0x2000
%define DMA_SCRPTR     0x3E000
%define DMA_SCRATCH    0x40000
%define DMA_ZERO_LEN   0x40000

%define SLOT_STRIDE    0x2000
%define SLOT_IN        0x000
%define SLOT_OUT       0x900
%define SLOT_EP0       0x1200
%define SLOT_INTR      0x1400
%define SLOT_HID       0x1600

%define SW_SLOTS       24
%define XHCI_CTRL_MAX  4
%define XHCI_TRY_MAX   8
%define HUB_DEPTH_MAX  3

%define TRB_NORMAL     (1 << 10)
%define TRB_SETUP      (2 << 10)
%define TRB_DATA       (3 << 10)
%define TRB_STATUS     (4 << 10)
%define TRB_LINK       (6 << 10)
%define TRB_CH         (1 << 4)
%define TRB_IOC        (1 << 5)
%define TRB_IDT        (1 << 6)
%define TRB_ISP        (1 << 2)
%define TRB_DIR_IN     (1 << 16)
%define TRB_TRT_IN     (3 << 16)
%define CMD_ENABLE     (9 << 10)
%define CMD_ADDR       (11 << 10)
%define CMD_CONFIG     (12 << 10)
%define CMD_EVAL       (13 << 10)
%define EVT_TRANSFER   32
%define EVT_CMD        33

; USB Legacy Support control/status: RsvdP bits to keep, RW1C bits to clear.
%define XHCI_LEGACY_KEEP ((0x7 << 1) | (0xFF << 5) | (0x7 << 17))
%define XHCI_LEGACY_ACK  (0x7 << 29)

%define XHCI_SETTLE_STEP_US     10000
%define XHCI_SETTLE_QUIET_STEPS 10
%define XHCI_SETTLE_MAX_US      1000000

struc SwSlot
    .used:      resd 1
    .is_kbd:    resd 1
    .hw:        resd 1
    .root:      resd 1
    .speed:     resd 1
    .mps:       resd 1
    .ep0_idx:   resd 1
    .ep0_cyc:   resd 1
    .tt_hub:    resd 1
    .tt_port:   resd 1
    .route:     resd 1
    .kbd_dci:   resd 1
    .intr_len:  resd 1
    .intr_idx:  resd 1
    .intr_cyc:  resd 1
    .pad0:      resd 1
    .armed_trb: resq 1
endstruc

struc XhciPriv
    .cap:       resq 1
    .op:        resq 1
    .db:        resq 1
    .rts:       resq 1
    .dma:       resq 1
    .wait_trb:  resq 1
    .csz:       resd 1
    .ports:     resd 1
    .slots_hw:  resd 1
    .cmd_idx:   resd 1
    .cmd_cyc:   resd 1
    .evt_idx:   resd 1
    .evt_cyc:   resd 1
    .n_kbds:    resd 1
    .req:       resb 8
    .slots:     resb SwSlot_size * SW_SLOTS
    .map:       resb Keymap_size
    .align_pad: resb 8 - (Keymap_size & 7)
endstruc

section .text

global xhci_device

extern pci_find_class_from
extern pci_read_bar0
extern mmio_map_uc
extern dma_claim_uc
extern xhci_scratch_count
extern xhci_scratch_fits
extern xhci_ep0_initial_mps
extern xhci_format_note
extern pit_delay_us
extern tsc_deadline_us
extern tsc_deadline_reached
extern keymap_reset
extern keymap_feed_hid
extern keymap_take
extern usb_find_boot_kbd
extern usb_is_hub

; int32 xhci_probe(InputDevice* rdi) -> eax = 1 if >= 1 keyboard attached
xhci_probe:
    push    rbx
    push    r12
    push    r13
    push    r14
    lea     rax, [rel xhci_note_buf]
    mov     [rdi + InputDevice.note], rax
    mov     [rel xhci_note_cur], rax
    mov     byte [rax], 0
    mov     dword [rel xhci_n_ctrls], 0
    mov     r12d, -1                    ; last BDF
    mov     r13d, XHCI_TRY_MAX
    xor     r14d, r14d                  ; any keyboard attached?
.next:
    test    r13d, r13d
    jz      .done
    cmp     dword [rel xhci_n_ctrls], XHCI_CTRL_MAX
    jae     .done
    dec     r13d
    mov     edi, 0x0C0330
    mov     esi, r12d
    call    pci_find_class_from
    cmp     eax, -1
    je      .no_more
    mov     r12d, eax
    mov     ecx, [rel xhci_n_ctrls]
    imul    ecx, ecx, XhciPriv_size
    lea     rbx, [rel xhci_ctrls]
    add     rbx, rcx
    mov     edi, r12d
    call    xhci_bring_up
    push    rax
    call    xhci_commit_note
    pop     rax
    cmp     eax, XHCI_NOTE_KEY
    jne     .next
    inc     dword [rel xhci_n_ctrls]
    mov     r14d, 1
    jmp     .next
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

; edi = packed bdf, rbx = XhciPriv*. Returns eax = XHCI_NOTE_* reason.
xhci_bring_up:
    push    r12
    mov     r12d, edi
    call    xhci_reset_priv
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

xhci_open_ports:
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_RUN
    call    xhci_start
    test    eax, eax
    jz      .halt
    call    xhci_remember_ports
    mov     dword [rel xhci_seen + XhciNote.reason], XHCI_NOTE_EMPTY
    call    xhci_scan_ports
    mov     eax, [rbx + XhciPriv.n_kbds]
    mov     [rel xhci_seen + XhciNote.kbds], eax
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

xhci_reset_priv:
    mov     rdi, rbx
    mov     ecx, XhciPriv_size
    xor     eax, eax
    cld
    rep     stosb
    lea     rdi, [rbx + XhciPriv.map]
    jmp     keymap_reset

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

; int32 xhci_poll(InputDevice* rdi) -> byte or -1
; Polls every active xHCI controller and every armed HID keyboard endpoint.
xhci_poll:
    push    rbx
    push    r12
    push    r13
    xor     r13d, r13d
.ctrl_loop:
    cmp     r13d, [rel xhci_n_ctrls]
    jae     .none
    imul    eax, r13d, XhciPriv_size
    lea     rbx, [rel xhci_ctrls]
    add     rbx, rax
    call    xhci_poll_ctrl
    cmp     eax, -1
    jne     .out
    inc     r13d
    jmp     .ctrl_loop
.none:
    mov     eax, -1
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

xhci_poll_ctrl:
    lea     rdi, [rbx + XhciPriv.map]
    call    keymap_take
    cmp     eax, -1
    jne     .done
    cmp     dword [rbx + XhciPriv.n_kbds], 0
    je      .empty
    mov     r12d, 16
.drain:
    call    xhci_event_pop
    test    eax, eax
    jz      .queued
    call    xhci_handle_kbd_event
    dec     r12d
    jnz     .drain
.queued:
    lea     rdi, [rbx + XhciPriv.map]
    jmp     keymap_take
.empty:
    mov     eax, -1
.done:
    ret

xhci_handle_kbd_event:
    mov     eax, [rel evt_stage + 12]
    shr     eax, 10
    and     eax, 63
    cmp     eax, EVT_TRANSFER
    jne     .ret
    mov     rax, [rel evt_stage]
    and     rax, ~15
    mov     rdi, rax
    call    xhci_find_kbd_by_trb
    cmp     eax, -1
    je      .ret
    push    r14
    mov     r14d, eax                   ; software slot index
    mov     ecx, [rel evt_stage + 8]
    mov     edx, ecx
    shr     ecx, 24                     ; completion code
    cmp     ecx, 6                      ; Stall Error
    je      .stall
    cmp     ecx, 1                      ; Success
    je      .feed
    cmp     ecx, 13                     ; Short Packet
    je      .feed
    ; Transient USB error: re-arm interrupt TRB so endpoint stays alive
    mov     edi, r14d
    call    xhci_post_interrupt
    pop     r14
    ret
.feed:
    and     edx, 0x00FFFFFF             ; residual bytes
    mov     edi, r14d
    call    xhci_sw_ptr
    mov     ecx, [rax + SwSlot.intr_len]
    sub     ecx, edx                    ; actual bytes transferred
    cmp     ecx, 8
    jb      .rearm
    mov     edi, r14d
    call    xhci_slot_dma
    lea     rsi, [rax + SLOT_HID]
    cmp     ecx, 9
    jne     .do_feed
    cmp     byte [rsi], 0
    je      .do_feed
    cmp     byte [rsi], 8
    ja      .do_feed
    cmp     byte [rsi + 2], 0           ; 1-byte Report ID + [mods, 0x00, k0..k5]
    jne     .do_feed
    inc     rsi
.do_feed:
    lea     rdi, [rbx + XhciPriv.map]
    call    keymap_feed_hid
.rearm:
    mov     edi, r14d
    call    xhci_post_interrupt
    pop     r14
    ret
.stall:
    mov     edi, r14d
    call    xhci_sw_ptr
    mov     dword [rax + SwSlot.is_kbd], 0
    pop     r14
.ret:
    ret

; rdi = completed TRB phys addr. Returns eax = software slot index or -1.
xhci_find_kbd_by_trb:
    xor     ecx, ecx
.scan:
    cmp     ecx, SW_SLOTS
    jae     .miss
    imul    edx, ecx, SwSlot_size
    lea     rax, [rbx + XhciPriv.slots + rdx]
    cmp     dword [rax + SwSlot.used], 0
    je      .next
    cmp     dword [rax + SwSlot.is_kbd], 0
    je      .next
    cmp     [rax + SwSlot.armed_trb], rdi
    je      .hit
.next:
    inc     ecx
    jmp     .scan
.hit:
    mov     eax, ecx
    ret
.miss:
    mov     eax, -1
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

xhci_handoff:
    push    r12
    mov     rax, [rbx + XhciPriv.cap]
    mov     ecx, [rax + 0x10]
    shr     ecx, 16
    test    ecx, ecx
    jz      .out
    lea     r12, [rax + rcx * 4]
    mov     ecx, 32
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
    ; USBLEGCTLSTS: keep the preserved bits, drop every SMI enable, and write
    ; ones to the three change bits to clear them. Firmware must not be
    ; interrupted by a controller this driver now owns.
    mov     eax, [r12 + 4]
    and     eax, XHCI_LEGACY_KEEP
    or      eax, XHCI_LEGACY_ACK
    mov     [r12 + 4], eax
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
    mov     esi, DMA_ZERO_LEN
    call    xhci_zero
    call    xhci_publish_scratch
    mov     rax, [rbx + XhciPriv.dma]
    lea     rdx, [rax + DMA_EVTRING]
    mov     [rax + DMA_ERST], rdx
    mov     dword [rax + DMA_ERST + 8], 64
    mov     dword [rax + DMA_ERST + 12], 0
    call    xhci_program_rings
    mov     rcx, [rbx + XhciPriv.op]
    mov     eax, [rbx + XhciPriv.slots_hw]
    cmp     eax, 32
    jbe     .slots
    mov     eax, 32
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

; Event ring segment table, event dequeue, command ring, and device context
; base. ERSTSZ goes first; ERSTBA is the write that arms the event ring.
xhci_program_rings:
    push    r12
    mov     r12, [rbx + XhciPriv.dma]
    mov     rax, [rbx + XhciPriv.rts]
    mov     dword [rax + 0x28], 1
    lea     rdi, [rax + 0x38]
    lea     rsi, [r12 + DMA_EVTRING]
    call    xhci_write64
    mov     rax, [rbx + XhciPriv.rts]
    lea     rdi, [rax + 0x30]
    lea     rsi, [r12 + DMA_ERST]
    call    xhci_write64
    mov     rax, [rbx + XhciPriv.op]
    lea     rdi, [rax + 0x18]
    lea     rsi, [r12 + DMA_CMDRING]
    or      rsi, 1
    call    xhci_write64
    mov     rax, [rbx + XhciPriv.op]
    lea     rdi, [rax + 0x30]
    mov     rsi, r12
    call    xhci_write64
    pop     r12
    ret

; rdi = register, rsi = value. A 64-bit xHCI register is written low dword
; first; some controllers do not decode a single 8-byte store.
xhci_write64:
    mov     [rdi], esi
    shr     rsi, 32
    mov     [rdi + 4], esi
    ret

; r12d = scratchpad page count. The controller expects zeroed pages.
xhci_publish_scratch:
    test    r12d, r12d
    jz      .none
    mov     rdi, [rbx + XhciPriv.dma]
    add     rdi, DMA_SCRATCH
    mov     esi, r12d
    shl     esi, 12
    call    xhci_zero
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
    and     eax, ~0x00FE0012
    or      eax, (1 << 9)
    mov     [rdx], eax
    inc     ecx
    jmp     .loop
.delay:
    jmp     xhci_settle_ports

; USB 2.0 tATTDB: a connection counts once it has held for 100 ms. Devices
; come back at their own pace after HCRST, so wait for the connected mask to
; hold still rather than sleeping a fixed time.
xhci_settle_ports:
    push    r12
    push    r13
    push    r14
    mov     edi, XHCI_SETTLE_MAX_US
    call    tsc_deadline_us
    mov     r14, rax
    call    xhci_connected_mask
    mov     r12d, eax
    xor     r13d, r13d                  ; consecutive unchanged steps
.step:
    mov     edi, XHCI_SETTLE_STEP_US
    call    pit_delay_us
    call    xhci_connected_mask
    cmp     eax, r12d
    je      .same
    mov     r12d, eax
    xor     r13d, r13d
    jmp     .bound
.same:
    inc     r13d
    cmp     r13d, XHCI_SETTLE_QUIET_STEPS
    jae     .out
.bound:
    mov     rdi, r14
    call    tsc_deadline_reached
    test    eax, eax
    jz      .step
.out:
    pop     r14
    pop     r13
    pop     r12
    ret

; Scans EVERY root port so an earlier HID macro/mouse dongle cannot hide the
; user's real keyboard on a higher port number.
xhci_scan_ports:
    push    r12
    push    r13
    push    r15
    xor     r15d, r15d
.port:
    cmp     r15d, [rbx + XhciPriv.ports]
    jae     .done
    mov     edi, r15d
    call    xhci_reset_port
    test    eax, eax
    jz      .next
    mov     r13d, eax
    call    xhci_alloc_sw
    cmp     eax, -1
    je      .done
    mov     r12d, eax
    mov     edi, r12d
    call    xhci_sw_ptr
    lea     edx, [r15 + 1]
    mov     [rax + SwSlot.root], edx
    mov     [rax + SwSlot.speed], r13d
    mov     dword [rax + SwSlot.route], 0
    mov     dword [rax + SwSlot.tt_hub], 0
    mov     dword [rax + SwSlot.tt_port], 0
    mov     edi, r12d
    call    xhci_open
    test    eax, eax
    jz      .next
    mov     edi, r12d
    xor     esi, esi                    ; hub depth = 0 on root port
    call    xhci_classify
.next:
    inc     r15d
    jmp     .port
.done:
    mov     eax, [rbx + XhciPriv.n_kbds]
    pop     r15
    pop     r13
    pop     r12
    ret

; edi = 0-based port. eax = speed 1..15, or 0 when nothing is enabled.
; Waits for BOTH PR==0 and PED==1, clears change bits, and honors 15 ms tRSTRCY.
xhci_reset_port:
    push    r12
    push    r13
    mov     eax, edi
    shl     eax, 4
    mov     r12, [rbx + XhciPriv.op]
    lea     r12, [r12 + 0x400 + rax]
    mov     eax, [r12]
    test    eax, 1                      ; CCS
    jz      .no
    ; SuperSpeed ports train in hardware to PED=1, PR=0 without a manual reset.
    test    eax, (1 << 1)
    jz      .hot_reset
    test    eax, (1 << 4)
    jnz     .hot_reset
    mov     ecx, eax
    shr     ecx, 10
    and     ecx, 15
    cmp     ecx, 4
    jae     .up
.hot_reset:
    mov     eax, [r12]
    and     eax, ~0x00FE0012
    or      eax, (1 << 9) | (1 << 4)    ; PP | PR
    mov     [r12], eax
    mov     edi, 200000
    call    tsc_deadline_us
    mov     r13, rax
.wait:
    mov     eax, [r12]
    test    eax, (1 << 4)               ; PR must clear before port is ready
    jnz     .chk_hot_dl
    test    eax, (1 << 1)               ; PED must be 1
    jnz     .up
.chk_hot_dl:
    mov     rdi, r13
    call    tsc_deadline_reached
    test    eax, eax
    jz      .wait
    ; Warm reset fallback for USB 3.x ports stuck in Compliance / SS.Inactive
    mov     eax, [r12]
    mov     ecx, eax
    shr     ecx, 10
    and     ecx, 15
    cmp     ecx, 4
    jb      .no
    and     eax, ~0x00FE0012
    or      eax, (1 << 9) | (1 << 31)   ; PP | WPR
    mov     [r12], eax
    mov     edi, 200000
    call    tsc_deadline_us
    mov     r13, rax
.warm:
    mov     eax, [r12]
    test    eax, (1 << 4) | (1 << 31)
    jnz     .chk_warm_dl
    test    eax, (1 << 1)
    jnz     .up
.chk_warm_dl:
    mov     rdi, r13
    call    tsc_deadline_reached
    test    eax, eax
    jz      .warm
    jmp     .no
.up:
    mov     eax, [r12]
    and     eax, ~0x00FE0012
    or      eax, (1 << 9) | 0x00FE0000  ; clear RW1CS change bits, keep PP=1, PED untouched
    mov     [r12], eax
    mov     edi, 15000                  ; USB 2.0 tRSTRCY >= 10 ms post-reset recovery
    call    pit_delay_us
    mov     eax, [r12]
    test    eax, (1 << 1)
    jz      .no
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
    mov     rdi, rax
    mov     ecx, SwSlot_size
    xor     eax, eax
    cld
    rep     stosb
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     dword [rax + SwSlot.used], 1
    mov     dword [rax + SwSlot.ep0_cyc], 1
    mov     dword [rax + SwSlot.intr_cyc], 1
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

; edi = software slot. Assigns initial speed-appropriate EP0 MPS and addresses device.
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
    cmp     edx, 32
    ja      .no
    mov     r13d, edx
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     [rax + SwSlot.hw], r13d
    mov     edi, [rax + SwSlot.speed]
    push    rax
    call    xhci_ep0_initial_mps
    mov     ecx, eax
    pop     rax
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
    test    eax, eax
    jz      .no
    inc     dword [rel xhci_seen + XhciNote.devs]
    mov     edi, 2000                   ; USB 2.0 tSETADDR = 2 ms
    call    pit_delay_us
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    ret

; r12d = software slot. For Full-Speed (speed == 1), reads 8-byte Device
; Descriptor and updates EP0 MaxPacketSize via Evaluate Context if 16/32/64.
xhci_sync_fs_mps:
    mov     edi, r12d
    call    xhci_sw_ptr
    cmp     dword [rax + SwSlot.speed], 1
    jne     .ok
    mov     dil, 0x80
    mov     sil, 6
    mov     dx, 0x0100
    xor     r8d, r8d
    mov     r9w, 8
    call    xhci_in
    test    eax, eax
    jz      .no
    mov     rax, [rbx + XhciPriv.dma]
    movzx   ecx, byte [rax + DMA_DATA + 7]
    cmp     ecx, 16
    je      .update
    cmp     ecx, 32
    je      .update
    cmp     ecx, 64
    je      .update
    jmp     .ok
.update:
    push    rcx
    mov     edi, r12d
    call    xhci_sw_ptr
    pop     rcx
    mov     [rax + SwSlot.mps], ecx
    push    rcx
    mov     edi, r12d
    call    xhci_slot_dma
    mov     r8, rax
    lea     rdi, [r8 + SLOT_IN]
    mov     esi, [rbx + XhciPriv.csz]
    imul    esi, 33
    push    r8
    call    xhci_zero
    pop     r8
    pop     rcx
    mov     dword [r8 + SLOT_IN + 4], 2 ; Add Context Flag A1 (EP0)
    mov     eax, [rbx + XhciPriv.csz]
    shl     eax, 1
    lea     rdi, [r8 + SLOT_IN + rax]
    shl     ecx, 16
    or      ecx, (3 << 1) | (4 << 3)
    mov     [rdi + 4], ecx
    call    xhci_evaluate
    ret
.ok:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; edi = software slot, esi = hub depth (0 = root, < HUB_DEPTH_MAX).
xhci_classify:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13d, esi
    call    xhci_sync_fs_mps
    test    eax, eax
    jz      .no
    mov     dil, 0x80
    mov     sil, 6
    mov     dx, 0x0100
    xor     r8d, r8d
    mov     r9w, 18
    call    xhci_in
    test    eax, eax
    jz      .no
    mov     rax, [rbx + XhciPriv.dma]
    movzx   r14d, byte [rax + DMA_DATA + 4] ; bDeviceClass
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
    cmp     eax, 1024
    jbe     .len
    mov     eax, 1024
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
    cmp     r13d, HUB_DEPTH_MAX
    jae     .no
    mov     rdi, [rbx + XhciPriv.dma]
    add     rdi, DMA_DATA
    mov     esi, r15d
    mov     edx, r14d
    call    usb_is_hub
    test    eax, eax
    jz      .no
    mov     edi, r12d
    mov     esi, r13d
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
    push    r14
    mov     r12d, edi
    movzx   edx, byte [rel kbd_info + BootKbd.config]
    test    edx, edx
    jnz     .set_cfg
    mov     edx, 1
.set_cfg:
    mov     dil, 0x00
    mov     sil, 9                      ; SET_CONFIGURATION
    xor     r8d, r8d
    xor     r9d, r9d
    call    xhci_nodata
    test    eax, eax
    jz      .no
    ; SET_PROTOCOL(Boot=0) is best-effort so SubClass=0 / quirky keyboards still work.
    movzx   r8d, byte [rel kbd_info + BootKbd.interface]
    mov     dil, 0x21
    mov     sil, 0x0B
    xor     edx, edx
    xor     r9d, r9d
    call    xhci_nodata
    test    eax, eax
    jz      .cfg_ep
    movzx   r8d, byte [rel kbd_info + BootKbd.interface]
    mov     dil, 0x21
    mov     sil, 0x0A                   ; SET_IDLE(0)
    xor     edx, edx
    xor     r9d, r9d
    call    xhci_nodata
.cfg_ep:
    movzx   eax, byte [rel kbd_info + BootKbd.ep]
    and     eax, 15
    shl     eax, 1
    inc     eax
    mov     r13d, eax                   ; DCI = ep_num * 2 + 1
    movzx   edi, byte [rel kbd_info + BootKbd.interval]
    mov     esi, r12d
    call    xhci_slot_speed
    mov     esi, eax
    call    xhci_interval
    mov     esi, eax
    movzx   r14d, word [rel kbd_info + BootKbd.mps]
    cmp     r14d, 8
    jae     .mps_ok
    mov     r14d, 8
.mps_ok:
    mov     edi, r13d
    mov     edx, r14d
    call    xhci_config_ep
    test    eax, eax
    jz      .no
    mov     ecx, r14d
    cmp     ecx, 64
    jbe     .len_ok
    mov     ecx, 64
.len_ok:
    mov     edi, r12d
    push    rcx
    call    xhci_sw_ptr
    pop     rcx
    mov     [rax + SwSlot.kbd_dci], r13d
    mov     [rax + SwSlot.intr_len], ecx
    mov     dword [rax + SwSlot.intr_idx], 0
    mov     dword [rax + SwSlot.intr_cyc], 1
    mov     dword [rax + SwSlot.is_kbd], 1
    mov     edi, r12d
    call    xhci_post_interrupt
    inc     dword [rbx + XhciPriv.n_kbds]
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r14
    pop     r13
    pop     r12
    ret

xhci_slot_speed:
    push    rdi
    mov     edi, esi
    call    xhci_sw_ptr
    mov     eax, [rax + SwSlot.speed]
    pop     rdi
    ret

; edi = hub software slot, esi = hub depth (0, 1, 2).
xhci_service_hub:
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi                   ; hub sw slot
    mov     [rsp], esi                  ; hub depth
    mov     rax, [rbx + XhciPriv.dma]
    movzx   edx, byte [rax + DMA_DATA + 5]
    test    edx, edx
    jnz     .set_cfg
    mov     edx, 1
.set_cfg:
    mov     dil, 0x00
    mov     sil, 9                      ; SET_CONFIGURATION
    xor     r8d, r8d
    xor     r9d, r9d
    call    xhci_nodata
    test    eax, eax
    jz      .no
    mov     esi, r12d
    call    xhci_slot_speed
    mov     ebp, eax                    ; ebp = hub speed
    cmp     ebp, 4
    jb      .hs_desc
    ; USB 3.0 SuperSpeed hub: SET_HUB_DEPTH + SuperSpeed Hub Descriptor (0x2A00)
    mov     dil, 0x20
    mov     sil, 12                     ; SET_HUB_DEPTH
    mov     edx, [rsp]
    xor     r8d, r8d
    xor     r9d, r9d
    call    xhci_nodata
    mov     dil, 0xA0
    mov     sil, 6
    mov     dx, 0x2A00
    xor     r8d, r8d
    mov     r9w, 12
    call    xhci_in
    test    eax, eax
    jnz     .got_desc
.hs_desc:
    mov     dil, 0xA0
    mov     sil, 6
    mov     dx, 0x2900
    xor     r8d, r8d
    mov     r9w, 8
    call    xhci_in
    test    eax, eax
    jz      .no
.got_desc:
    mov     rax, [rbx + XhciPriv.dma]
    movzx   r14d, byte [rax + DMA_DATA + 2] ; bNbrPorts
    movzx   r15d, byte [rax + DMA_DATA + 5] ; bPwrOn2PwrGood
    movzx   edx, byte [rax + DMA_DATA + 3]  ; wHubCharacteristics low byte
    shr     edx, 5
    and     edx, 3                      ; TTT (TT Think Time)
    test    r14d, r14d
    jz      .no
    cmp     r14d, 15
    jbe     .ports_ok
    mov     r14d, 15
.ports_ok:
    mov     edi, r14d
    mov     esi, edx
    call    xhci_mark_hub
    test    eax, eax
    jz      .no
    xor     r13d, r13d
.power:
    inc     r13d
    cmp     r13d, r14d
    ja      .powered
    mov     dil, 0x23
    mov     sil, 3                      ; SET_FEATURE
    mov     dx, 8                       ; PORT_POWER (USB2=8; harmless/valid before SS scan)
    cmp     ebp, 4
    jb      .do_pwr
    mov     dx, 8
.do_pwr:
    mov     r8d, r13d
    xor     r9d, r9d
    call    xhci_nodata
    jmp     .power
.powered:
    imul    eax, r15d, 2000
    cmp     eax, 100000
    jae     .cap_delay
    mov     eax, 100000                 ; minimum 100 ms downstream debounce
.cap_delay:
    cmp     eax, 250000
    jbe     .delay
    mov     eax, 250000
.delay:
    mov     edi, eax
    call    pit_delay_us
    xor     r13d, r13d
.child:
    inc     r13d
    cmp     r13d, r14d
    ja      .done
    mov     dil, 0xA3
    xor     esi, esi                    ; GET_STATUS
    xor     edx, edx
    mov     r8d, r13d
    mov     r9w, 4
    call    xhci_in
    test    eax, eax
    jz      .child
    mov     rax, [rbx + XhciPriv.dma]
    movzx   eax, word [rax + DMA_DATA]
    test    eax, 1                      ; PORT_CONNECTION
    jz      .child
    mov     dil, 0x23
    mov     sil, 3                      ; SET_FEATURE
    mov     dx, 4                       ; PORT_RESET
    mov     r8d, r13d
    xor     r9d, r9d
    call    xhci_nodata
    test    eax, eax
    jz      .child
    call    xhci_hub_reset_wait
    test    eax, eax
    jz      .child
    mov     edi, [rsp]                  ; hub depth
    call    xhci_open_child
    jmp     .child
.done:
    mov     eax, [rbx + XhciPriv.n_kbds]
    jmp     .out
.no:
    xor     eax, eax
.out:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; r13d = hub port. Waits for PORT_RESET==0 and PORT_ENABLE==1, clears C_PORT_RESET,
; and waits 15 ms tRSTRCY before reading final port status into DMA_DATA.
xhci_hub_reset_wait:
    push    r14
    mov     r14d, 15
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
    test    eax, (1 << 4)               ; PORT_RESET still active?
    jz      .settled
    dec     r14d
    jnz     .poll
    jmp     .no
.settled:
    test    eax, (1 << 1)               ; PORT_ENABLE
    jz      .no
    ; Clear C_PORT_RESET (feature 20)
    mov     dil, 0x23
    mov     sil, 1                      ; CLEAR_FEATURE
    mov     dx, 20                      ; C_PORT_RESET
    mov     r8d, r13d
    xor     r9d, r9d
    call    xhci_nodata
    mov     edi, 15000                  ; 15 ms tRSTRCY recovery
    call    pit_delay_us
    mov     dil, 0xA3
    xor     esi, esi
    xor     edx, edx
    mov     r8d, r13d
    mov     r9w, 4
    call    xhci_in
    test    eax, eax
    jz      .no
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r14
    ret

; r12d = parent hub sw slot, r13d = hub port (1..15), ebp = parent hub speed,
; edi = parent hub depth (0..2).
xhci_open_child:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15d, edi                   ; parent depth
    mov     rax, [rbx + XhciPriv.dma]
    movzx   eax, word [rax + DMA_DATA]
    cmp     ebp, 4
    jb      .usb2_speed
    mov     r14d, 4                     ; SuperSpeed hub downstream port
    jmp     .alloc
.usb2_speed:
    mov     r14d, 1                     ; Full-Speed
    test    eax, (1 << 9)
    jz      .chk_hs
    mov     r14d, 2                     ; Low-Speed
    jmp     .alloc
.chk_hs:
    test    eax, (1 << 10)
    jz      .alloc
    mov     r14d, 3                     ; High-Speed
.alloc:
    call    xhci_alloc_sw
    cmp     eax, -1
    je      .no
    mov     ecx, eax                    ; child sw slot
    push    rcx
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     r8, rax                     ; parent SwSlot*
    pop     rcx
    push    rcx
    push    r8
    mov     edi, ecx
    call    xhci_sw_ptr
    pop     r8
    pop     rcx
    mov     [rax + SwSlot.speed], r14d
    mov     edx, [r8 + SwSlot.root]
    mov     [rax + SwSlot.root], edx
    ; Route String: parent_route | (port << (depth * 4))
    mov     edx, r13d
    and     edx, 15
    push    rcx
    mov     ecx, r15d
    shl     ecx, 2
    shl     edx, cl
    pop     rcx
    or      edx, [r8 + SwSlot.route]
    mov     [rax + SwSlot.route], edx
    ; TT Hub/Port ONLY for Low/Full-Speed children (xHCI Spec 6.2.2.2)
    mov     dword [rax + SwSlot.tt_hub], 0
    mov     dword [rax + SwSlot.tt_port], 0
    cmp     r14d, 2
    ja      .open_it
    cmp     dword [r8 + SwSlot.speed], 3
    jne     .inherit_tt
    mov     edx, [r8 + SwSlot.hw]
    mov     [rax + SwSlot.tt_hub], edx
    mov     [rax + SwSlot.tt_port], r13d
    jmp     .open_it
.inherit_tt:
    mov     edx, [r8 + SwSlot.tt_hub]
    mov     [rax + SwSlot.tt_hub], edx
    mov     edx, [r8 + SwSlot.tt_port]
    mov     [rax + SwSlot.tt_port], edx
.open_it:
    mov     r12d, ecx                   ; child sw slot
    mov     edi, r12d
    call    xhci_open
    test    eax, eax
    jz      .no
    mov     edi, r12d
    lea     esi, [r15 + 1]
    call    xhci_classify
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; r12d = hub sw slot, edi = port count, esi = TTT (0..3).
; Uses Configure Endpoint (CMD_CONFIG), NOT Evaluate Context, because xHCI 6.2.2.3
; ignores Hub and Number of Ports on Evaluate Context!
xhci_mark_hub:
    push    r12
    push    r13
    push    r14
    mov     r13d, edi
    mov     r14d, esi
    mov     edi, r12d
    call    xhci_slot_dma
    mov     r8, rax
    mov     eax, [rbx + XhciPriv.csz]
    lea     rdi, [r8 + SLOT_IN]
    mov     esi, eax
    imul    esi, 33
    push    r8
    call    xhci_zero
    pop     r8
    lea     rdi, [r8 + SLOT_OUT]
    mov     eax, [rbx + XhciPriv.csz]
    lea     rsi, [r8 + SLOT_IN + rax]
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
    or      dword [rsi], (1 << 26)      ; Hub = 1
    mov     eax, [rsi + 4]
    and     eax, 0x00FFFFFF
    mov     edx, r13d
    shl     edx, 24
    or      eax, edx                    ; Number of Ports
    mov     [rsi + 4], eax
    mov     edi, r12d
    push    r8
    push    rsi
    call    xhci_sw_ptr
    pop     rsi
    pop     r8
    cmp     dword [rax + SwSlot.speed], 3
    jne     .clr_state
    mov     eax, [rsi + 8]
    and     eax, ~(3 << 16)
    and     r14d, 3
    shl     r14d, 16
    or      eax, r14d                   ; HS Hub TT Think Time
    mov     [rsi + 8], eax
.clr_state:
    mov     dword [rsi + 12], 0         ; Clear Slot State & Addr in Input Context
    mov     dword [r8 + SLOT_IN + 4], 1 ; Add Context Flag A0 (Slot Context)
    mov     edi, r12d
    push    r8
    call    xhci_sw_ptr
    pop     r8
    mov     ecx, [rax + SwSlot.hw]
    lea     rdi, [r8 + SLOT_IN]
    xor     esi, esi
    mov     edx, CMD_CONFIG
    call    xhci_command
    pop     r14
    pop     r13
    pop     r12
    ret

; r12d = software slot, edi = DCI, esi = interval, edx = max packet.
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
    push    r8
    call    xhci_zero
    pop     r8
    lea     rdi, [r8 + SLOT_OUT]
    mov     eax, [rbx + XhciPriv.csz]
    lea     rsi, [r8 + SLOT_IN + rax]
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
    mov     dword [rsi + 12], 0         ; Clear Slot State & Addr per xHCI 6.2.2.2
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
    mov     [r8 + SLOT_IN + 4], eax
    mov     edi, r12d
    push    r8
    call    xhci_sw_ptr
    pop     r8
    mov     ecx, [rax + SwSlot.hw]
    lea     rdi, [r8 + SLOT_IN]
    xor     esi, esi
    mov     edx, CMD_CONFIG
    call    xhci_command
    pop     r15
    pop     r14
    pop     r13
    ret

; edi = software slot index. Zeroes its 64B HID buffer and posts an Interrupt-IN TRB.
xhci_post_interrupt:
    push    r12
    push    r13
    mov     r12d, edi
    call    xhci_slot_dma
    mov     r13, rax
    lea     rdi, [r13 + SLOT_HID]
    mov     esi, 64
    call    xhci_zero
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     r8, rax                     ; SwSlot*
    lea     rax, [r13 + SLOT_HID]
    mov     [rel trb_stage], rax
    mov     ecx, [r8 + SwSlot.intr_len]
    mov     [rel trb_stage + 8], ecx
    mov     dword [rel trb_stage + 12], TRB_NORMAL | TRB_IOC | TRB_ISP
    lea     rdi, [r13 + SLOT_INTR]
    lea     rsi, [r8 + SwSlot.intr_idx]
    lea     rdx, [r8 + SwSlot.intr_cyc]
    push    r8
    call    xhci_ring_emit
    pop     r8
    mov     [r8 + SwSlot.armed_trb], rax
    mfence
    mov     esi, [r8 + SwSlot.hw]
    mov     edx, [r8 + SwSlot.kbd_dci]
    pop     r13
    pop     r12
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
    mov     eax, 4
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
    mov     edi, r12d
    call    xhci_sw_ptr
    mov     edx, [rax + SwSlot.route]
    and     edx, 0x000FFFFF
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
    mov     edx, [rax + SwSlot.tt_hub]
    mov     ecx, [rax + SwSlot.tt_port]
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
    mov     dword [r13 + SLOT_IN + 4], 3
    pop     r13
    pop     r12
    ret

xhci_address:
    push    r12
    mov     r12d, edi
    call    xhci_slot_dma
    add     rax, SLOT_IN
    mov     r8, rax
    mov     edi, r12d
    push    r8
    call    xhci_sw_ptr
    pop     r8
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
    push    rcx
    mov     edi, r12d
    call    xhci_slot_dma
    pop     rcx
    lea     rdi, [rax + SLOT_IN]
    xor     esi, esi
    mov     edx, CMD_EVAL
    jmp     xhci_command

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
    ; Setup, Data, and Status are three TDs. No chain bit joins them.
    mov     eax, TRB_SETUP | TRB_IDT
    test    r13d, r13d
    jz      .setup_ctrl
    or      eax, TRB_TRT_IN
.setup_ctrl:
    mov     [rel trb_stage + 12], eax
    push    r8
    call    xhci_ep0_emit
    pop     r8
    test    r13d, r13d
    jz      .status
    test    r8d, r8d
    jz      .status
    mov     rax, r15
    mov     [rel trb_stage], rax
    mov     [rel trb_stage + 8], r8d
    mov     dword [rel trb_stage + 12], TRB_DATA | TRB_DIR_IN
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
    push    r9
    call    xhci_slot_dma
    pop     r9
    lea     rdi, [rax + SLOT_EP0]
    lea     rsi, [r9 + SwSlot.ep0_idx]
    lea     rdx, [r9 + SwSlot.ep0_cyc]
    jmp     xhci_ring_emit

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
    jne     .other
    mov     eax, [rel evt_stage + 8]
    shr     eax, 24
    cmp     eax, 1
    jne     .no
    mov     eax, [rel evt_stage + 12]
    shr     eax, 24
    mov     r13d, eax
    mov     eax, 1
    jmp     .out
.other:
    ; Preserve any early keyboard transfer events while enumerating later ports!
    call    xhci_handle_kbd_event
    jmp     .wait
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
    jne     .other_xfer
    mov     eax, [rel evt_stage + 8]
    shr     eax, 24
    cmp     eax, 1
    je      .yes
    cmp     eax, 13
    je      .yes
    jmp     .no
.other_xfer:
    call    xhci_handle_kbd_event
    jmp     .wait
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
    mov     rdi, [rbx + XhciPriv.rts]
    add     rdi, 0x38
    mov     rsi, r9
    call    xhci_write64
    mov     eax, 1
    ret
.empty:
    xor     eax, eax
    ret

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

xhci_op_read:
    mov     rax, [rbx + XhciPriv.op]
    mov     eax, [rax + rsi]
    ret

xhci_op_write:
    mov     rax, [rbx + XhciPriv.op]
    mov     [rax + rsi], edx
    ret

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

xhci_sw_ptr:
    imul    eax, edi, SwSlot_size
    lea     rax, [rbx + XhciPriv.slots + rax]
    ret

xhci_slot_dma:
    mov     eax, edi
    shl     rax, 13
    add     rax, [rbx + XhciPriv.dma]
    add     rax, DMA_SLOTS
    ret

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
    dq xhci_ctrls
    dq 0

section .bss
alignb 8
xhci_n_ctrls:
    resd 1
alignb 8
xhci_ctrls:
    resb XhciPriv_size * XHCI_CTRL_MAX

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
