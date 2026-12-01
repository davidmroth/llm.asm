; ============================================================================
; os/drivers.asm — Pure x86-64 Bare-Metal Hardware Drivers
;
;   1. COM1 Serial UART (0x3F8, 115200 8N1) — raw UTF-8 TX & RX
;   2. VGA Text Mode (0xB8000, 80x25, color attributes, HW cursor, scrolling,
;      clean UTF-8 decoder with Cyrillic transliteration on VGA)
;   3. PS/2 Keyboard Controller (0x60/0x64 polling, scancode set 1 -> ASCII)
;   4. PIT Channel 2 + RDTSC calibrated nanosecond timer & microsecond delay
;   5. QEMU / Bochs / ACPI clean poweroff
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

section .text

global serial_init
global serial_is_present
global serial_putc
global serial_try_getc
global vga_clear
global vga_set_color
global vga_putc_utf8
global console_write
global console_write_cstr
global console_putc
global console_readline
global console_status_write
global pit_delay_us
global timer_init
global timer_ns
global qemu_shutdown
global g_tsc_hz
global g_tsc_mhz
global tsc_deadline_us
global tsc_deadline_reached

extern input_poll
extern power_boot_idle_wait
extern power_note_activity
extern power_meter_tick
extern fb_status_write

extern g_boot_tsc
extern fb_prepare
extern fb_clear
extern fb_emit_ascii
extern fb_update_cursor
extern fb_set_attr
extern fb_active

; ============================================================================
; 1. COM1 Serial Driver (0x3F8, 115200 8N1)
;
; Laptops without a legacy 16550 UART on LPC/eSPI return 0xFF on unclaimed I/O
; ports. Probing the scratch register + LSR avoids treating floating 0xFF reads
; as continuous input bytes (which would starve keyboards and CPU idle sleep).
; ============================================================================
serial_init:
    mov     byte [rel g_serial_present], 0
    call    serial_detect_scratch
    test    eax, eax
    jz      .absent

    mov     dx, COM1_IER
    xor     al, al
    out     dx, al                      ; Disable interrupts

    mov     dx, COM1_LCR
    mov     al, 0x80                    ; Enable DLAB
    out     dx, al

    mov     dx, COM1_PORT
    mov     al, 0x01                    ; Divisor low = 1 (115200 baud)
    out     dx, al
    mov     dx, COM1_IER
    xor     al, al                      ; Divisor high = 0
    out     dx, al

    mov     dx, COM1_LCR
    mov     al, 0x03                    ; 8 bits, no parity, 1 stop bit, DLAB=0
    out     dx, al

    mov     dx, COM1_FCR
    mov     al, 0xC7                    ; Enable FIFO, clear TX/RX, 14-byte thresh
    out     dx, al

    mov     dx, COM1_MCR
    mov     al, 0x03                    ; DTR + RTS
    out     dx, al

    mov     dx, COM1_LSR
    in      al, dx
    cmp     al, 0xFF                    ; Floating bus check after init
    je      .absent
    mov     byte [rel g_serial_present], 1
.absent:
    ret

; Internal: verify 16550 scratch register (0x3FF) holds 0x5A and 0xA5 across bus clear.
serial_detect_scratch:
    mov     dx, COM1_SCR
    mov     al, 0x5A
    out     dx, al
    xor     al, al
    out     0x80, al
    in      al, dx
    cmp     al, 0x5A
    jne     .no
    mov     al, 0xA5
    out     dx, al
    xor     al, al
    out     0x80, al
    in      al, dx
    cmp     al, 0xA5
    jne     .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; int32 serial_is_present(void) -> eax = 1 if 16550 UART detected at 0x3F8
serial_is_present:
    movzx   eax, byte [rel g_serial_present]
    ret

; void serial_putc(uint8 al)
; boot.asm and the framebuffer logger call this with the byte in AL and
; expect rdi, rsi, and rcx preserved.
serial_putc:
    cmp     byte [rel g_serial_present], 0
    je      .skip
    push    rcx
    mov     r8b, al
    mov     dx, COM1_LSR
    mov     ecx, 100000
.wait:
    in      al, dx
    cmp     al, 0xFF
    je      .bail
    test    al, 0x20                    ; THRE (Transmit Holding Register Empty)
    jnz     .send
    dec     ecx
    jnz     .wait
.bail:
    pop     rcx
.skip:
    ret
.send:
    mov     dx, COM1_PORT
    mov     al, r8b
    out     dx, al
    pop     rcx
    ret

; int32 serial_try_getc(void) -> eax = byte (0..255) or -1 if empty / error
serial_try_getc:
    cmp     byte [rel g_serial_present], 0
    je      .none
    mov     dx, COM1_LSR
    in      al, dx
    cmp     al, 0xFF                    ; Floating bus guard
    je      .none
    test    al, 0x01                    ; DR (Data Ready)
    jz      .none
    mov     cl, al
    mov     dx, COM1_PORT
    in      al, dx                      ; Always pop FIFO byte
    test    cl, 0x18                    ; Reject Break Interrupt / Framing Error
    jnz     .none
    movzx   eax, al
    ret
.none:
    mov     eax, -1
    ret

; ============================================================================
; 2. VGA Text Mode Driver (0xB8000, 80x25)
; ============================================================================

; void vga_clear(uint8 attr in dil)
vga_clear:
    mov     [rel vga_attr], dil
    mov     dword [rel vga_row], 0
    mov     dword [rel vga_col], 0
    mov     dword [rel utf8_rem], 0
    mov     dword [rel utf8_cp], 0
    call    fb_prepare
    test    eax, eax
    jz      .vga_text
    mov     dil, [rel vga_attr]
    call    fb_clear
    jmp     console_status_repaint
.vga_text:
    mov     dil, [rel vga_attr]
    movzx   eax, dil
    shl     eax, 8
    or      eax, 0x20                   ; space + attr
    mov     edx, eax
    shl     eax, 16
    or      eax, edx                    ; 2 cells in eax
    mov     rdi, VGA_MEM
    mov     ecx, (VGA_COLS * VGA_TEXT_ROWS) / 2
    cld
    rep     stosd
    call    vga_update_cursor
    jmp     console_status_repaint

; void vga_set_color(uint8 attr in dil)
vga_set_color:
    mov     [rel vga_attr], dil
    call    fb_set_attr
    ret

; Internal: update hardware VGA cursor via CRTC 0x3D4/0x3D5
vga_update_cursor:
    cmp     byte [rel fb_active], 0
    je      .vga_hw
    jmp     fb_update_cursor
.vga_hw:
    mov     eax, [rel vga_row]
    imul    eax, eax, VGA_COLS
    add     eax, [rel vga_col]
    mov     ecx, eax

    mov     dx, VGA_CRTC_IDX
    mov     al, 0x0F                    ; Cursor Location Low
    out     dx, al
    mov     dx, VGA_CRTC_DATA
    mov     al, cl
    out     dx, al

    mov     dx, VGA_CRTC_IDX
    mov     al, 0x0E                    ; Cursor Location High
    out     dx, al
    mov     dx, VGA_CRTC_DATA
    mov     al, ch
    out     dx, al
    ret

; Internal: scroll VGA screen up by 1 line
vga_scroll:
    push    rdi
    push    rsi
    push    rcx
    mov     rdi, VGA_MEM
    mov     rsi, VGA_MEM + (VGA_COLS * 2)
    mov     ecx, ((VGA_TEXT_ROWS - 1) * VGA_COLS) / 2
    cld
    rep     movsd

    ; Clear bottom row with current attribute
    movzx   eax, byte [rel vga_attr]
    shl     eax, 8
    or      eax, 0x20
    mov     edx, eax
    shl     eax, 16
    or      eax, edx
    mov     ecx, VGA_COLS / 2
    rep     stosd
    mov     dword [rel vga_row], VGA_TEXT_ROWS - 1
    pop     rcx
    pop     rsi
    pop     rdi
    ret

; Internal: emit a single ASCII byte (al) to VGA text buffer
vga_emit_ascii:
    cmp     byte [rel fb_active], 0
    je      .vga_text
    jmp     fb_emit_ascii
.vga_text:
    cmp     al, 10                      ; '\n'
    je      .newline
    cmp     al, 13                      ; '\r'
    je      .cr
    cmp     al, 8                       ; '\b'
    je      .bs
    cmp     al, 9                       ; '\t'
    je      .tab

    ; Printable ASCII 0x20..0x7E
    cmp     al, 0x20
    jb      .ret
    cmp     al, 0x7E
    ja      .ret

    mov     ecx, [rel vga_row]
    imul    ecx, ecx, VGA_COLS
    add     ecx, [rel vga_col]
    mov     ah, [rel vga_attr]
    mov     rdx, VGA_MEM
    mov     [rdx + rcx*2], ax

    mov     eax, [rel vga_col]
    inc     eax
    cmp     eax, VGA_COLS
    jb      .store_col
    xor     eax, eax
    mov     [rel vga_col], eax
    jmp     .advance_row
.store_col:
    mov     [rel vga_col], eax
    ret

.cr:
    mov     dword [rel vga_col], 0
    ret

.bs:
    mov     eax, [rel vga_col]
    test    eax, eax
    jz      .ret
    dec     eax
    mov     [rel vga_col], eax
    mov     ecx, [rel vga_row]
    imul    ecx, ecx, VGA_COLS
    add     ecx, eax
    mov     ah, [rel vga_attr]
    mov     al, ' '
    mov     rdx, VGA_MEM
    mov     [rdx + rcx*2], ax
    ret

.tab:
    mov     al, ' '
    call    vga_emit_ascii
    mov     eax, [rel vga_col]
    test    eax, 3
    jnz     .tab
    ret

.newline:
    mov     dword [rel vga_col], 0
.advance_row:
    mov     eax, [rel vga_row]
    inc     eax
    cmp     eax, VGA_TEXT_ROWS
    jb      .store_row
    call    vga_scroll
    ret
.store_row:
    mov     [rel vga_row], eax
.ret:
    ret

; void vga_putc_utf8(uint8 byte in dil)
; Streams UTF-8 bytes cleanly onto VGA text mode:
;   - ASCII passes straight through
;   - Cyrillic (U+0410..U+044F, U+0401, U+0451) transliterates cleanly to ASCII
;   - Common Unicode dashes/quotes map to '-', '\'', '"'
;   - Other non-ASCII renders as '?' (COM1 serial ALWAYS gets raw UTF-8!)
vga_putc_utf8:
    movzx   eax, dil
    cmp     eax, 0x80
    jb      .ascii_fast

    ; Continuation byte 10xxxxxx?
    mov     ecx, eax
    and     ecx, 0xC0
    cmp     ecx, 0x80
    je      .cont

    ; Leading byte of multi-byte UTF-8 sequence
    cmp     eax, 0xE0
    jb      .lead2
    cmp     eax, 0xF0
    jb      .lead3
    ; 4-byte sequence
    and     eax, 0x07
    mov     [rel utf8_cp], eax
    mov     dword [rel utf8_rem], 3
    ret
.lead3:
    and     eax, 0x0F
    mov     [rel utf8_cp], eax
    mov     dword [rel utf8_rem], 2
    ret
.lead2:
    and     eax, 0x1F
    mov     [rel utf8_cp], eax
    mov     dword [rel utf8_rem], 1
    ret

.cont:
    mov     ecx, [rel utf8_rem]
    test    ecx, ecx
    jz      .ret
    mov     edx, [rel utf8_cp]
    shl     edx, 6
    and     eax, 0x3F
    or      edx, eax
    mov     [rel utf8_cp], edx
    dec     ecx
    mov     [rel utf8_rem], ecx
    jnz     .ret

    ; Complete Unicode codepoint in edx!
    ; Map Cyrillic U+0410..U+044F -> single ASCII translit char
    cmp     edx, 0x0401                 ; 'Ё'
    je      .emit_E
    cmp     edx, 0x0451                 ; 'ё'
    je      .emit_e
    cmp     edx, 0x0410
    jb      .chk_punct
    cmp     edx, 0x044F
    ja      .chk_punct
    sub     edx, 0x0410
    lea     rax, [rel cyr_ascii_tbl]
    movzx   eax, byte [rax + rdx]
    jmp     vga_emit_ascii

.chk_punct:
    cmp     edx, 0x2013                 ; en-dash
    je      .emit_dash
    cmp     edx, 0x2014                 ; em-dash
    je      .emit_dash
    cmp     edx, 0x2018                 ; left single quote
    je      .emit_sq
    cmp     edx, 0x2019                 ; right single quote
    je      .emit_sq
    cmp     edx, 0x201C                 ; left double quote
    je      .emit_dq
    cmp     edx, 0x201D                 ; right double quote
    je      .emit_dq
    cmp     edx, 0x2022                 ; bullet
    je      .emit_star
    mov     al, '?'
    jmp     vga_emit_ascii

.emit_E:    mov al, 'E'
            jmp vga_emit_ascii
.emit_e:    mov al, 'e'
            jmp vga_emit_ascii
.emit_dash: mov al, '-'
            jmp vga_emit_ascii
.emit_sq:   mov al, "'"
            jmp vga_emit_ascii
.emit_dq:   mov al, '"'
            jmp vga_emit_ascii
.emit_star: mov al, '*'
            jmp vga_emit_ascii

.ascii_fast:
    mov     dword [rel utf8_rem], 0
    jmp     vga_emit_ascii
.ret:
    ret

; ============================================================================
; Unified Console Output (COM1 Raw UTF-8 + VGA Text Mode)
; ============================================================================

; void console_putc(uint8 ch in dil)
console_putc:
    push    rbx
    mov     bl, dil
    movzx   edi, bl
    call    vga_putc_utf8
    mov     al, bl
    call    serial_putc
    call    vga_update_cursor
    pop     rbx
    ret

; void console_write(const void *buf in rdi, uint64 len in rsi)
; Batches VGA CRTC hardware cursor update to once per write (4x fewer KVM exits).
console_write:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    movzx   eax, byte [r12 + rbx]
    push    rax
    mov     edi, eax
    call    vga_putc_utf8
    pop     rax
    call    serial_putc
    inc     rbx
    jmp     .lp
.done:
    call    vga_update_cursor
    pop     r13
    pop     r12
    pop     rbx
    ret

; void console_write_cstr(const char *s in rdi)
console_write_cstr:
    push    rbx
    mov     rbx, rdi
.lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .done
    push    rax
    mov     edi, eax
    call    vga_putc_utf8
    pop     rax
    call    serial_putc
    inc     rbx
    jmp     .lp
.done:
    call    vga_update_cursor
    pop     rbx
    ret

; ============================================================================
; Status line: one row of live state at the bottom of the screen.
; It is not sent to the serial port; a log should not fill with a line that
; repeats every second.
; ============================================================================

; void console_status_write(const char *text in rdi)
; Keeps a copy so a screen clear can put the line back.
console_status_write:
    lea     rdx, [rel status_text]
    mov     ecx, CONSOLE_STATUS_MAX - 1
.copy:
    mov     al, [rdi]
    test    al, al
    jz      .end
    mov     [rdx], al
    inc     rdi
    inc     rdx
    dec     ecx
    jnz     .copy
.end:
    mov     byte [rdx], 0
    jmp     console_status_repaint

console_status_repaint:
    lea     rdi, [rel status_text]
    cmp     byte [rel fb_active], 0
    jne     fb_status_write
    jmp     vga_status_write

; rdi = text. Fills the whole row so a shorter line leaves nothing behind.
vga_status_write:
    mov     rsi, rdi
    mov     rdi, VGA_MEM + (VGA_STATUS_ROW * VGA_COLS * 2)
    mov     ecx, VGA_COLS
    mov     ah, VGA_ATTR_STATUS
    cld
.cell:
    mov     al, ' '
    cmp     byte [rsi], 0
    je      .put
    mov     al, [rsi]
    inc     rsi
.put:
    stosw
    dec     ecx
    jnz     .cell
    ret

; ============================================================================
; Interactive Line Reader. The input bus owns serial and every keyboard.
; int64 console_readline(char *buf in rdi, uint64 max_len in rsi)
; Returns length >= 0 (NUL-terminated), or -1 on Ctrl-D (EOF).
; ============================================================================
console_readline:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; buf
    lea     r13, [rsi - 1]              ; max chars (leave room for NUL)
    xor     ebx, ebx                    ; len = 0

.poll:
    call    input_poll
    cmp     eax, -1
    jne     .got_char
    call    power_boot_idle_wait
    call    power_meter_tick
    jmp     .poll

.got_char:
    push    rax
    call    power_note_activity
    pop     rax
    ; Ignore trailing '\n' right after '\r'
    cmp     eax, 10
    jne     .not_lf_after_cr
    cmp     byte [rel last_was_cr], 0
    je      .enter
    mov     byte [rel last_was_cr], 0
    jmp     .poll

.not_lf_after_cr:
    mov     byte [rel last_was_cr], 0

    cmp     eax, 13                     ; '\r'
    je      .got_cr
    cmp     eax, 4                      ; Ctrl-D (EOF)
    je      .got_eof
    cmp     eax, 8                      ; Backspace
    je      .got_bs
    cmp     eax, 127                    ; DEL (Backspace over serial)
    je      .got_bs

    ; Accept printable ASCII & UTF-8 bytes >= 0x20
    cmp     eax, 0x20
    jb      .poll
    cmp     rbx, r13
    jae     .poll

    mov     [r12 + rbx], al
    inc     rbx
    mov     edi, eax
    call    console_putc
    jmp     .poll

.got_bs:
    test    rbx, rbx
    jz      .poll
    dec     rbx
    ; Echo "\b \b" to COM1 and '\b' to VGA
    mov     al, 8
    call    serial_putc
    mov     al, ' '
    call    serial_putc
    mov     al, 8
    call    serial_putc
    mov     dil, 8
    call    vga_putc_utf8
    call    vga_update_cursor
    jmp     .poll

.got_cr:
    mov     byte [rel last_was_cr], 1
.enter:
    mov     byte [r12 + rbx], 0
    mov     edi, 10
    call    console_putc
    mov     rax, rbx
    pop     r13
    pop     r12
    pop     rbx
    ret

.got_eof:
    mov     byte [r12 + rbx], 0
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 4. RDTSC Timer
;
; Port 0x61 bit 5 is the PC-speaker timer output. On this UEFI laptop that
; bit stays low, so a poll of it never returns. The old timer_init ran that
; poll immediately after clearing the panel, which left a single cursor at
; the top-left and never reached the banner.
; ============================================================================

; void tsc_spin_cycles(uint64 cycles in rdi)
tsc_spin_cycles:
    test    rdi, rdi
    jnz     .go
    ret
.go:
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
.spin:
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, rcx
    cmp     rax, rdi
    jb      .spin
    ret

; void pit_delay_us(uint64 us in rdi)
; Name kept for the SMP callers. The wait is an RDTSC spin, not the PIT.
pit_delay_us:
    push    rbx
    push    r12
    mov     r12, rdi
    mov     rbx, [rel g_tsc_hz]
    test    rbx, rbx
    jnz     .chunk
    mov     rbx, 2000000000
.chunk:
    test    r12, r12
    jz      .done
    mov     rax, r12
    mov     rcx, 100000
    cmp     rax, rcx
    jbe     .span
    mov     rax, rcx
.span:
    sub     r12, rax
    mul     rbx                         ; rdx:rax = us * tsc_hz
    mov     rcx, 1000000
    div     rcx                         ; rax = cycles
    mov     rdi, rax
    call    tsc_spin_cycles
    jmp     .chunk
.done:
    pop     r12
    pop     rbx
    ret

; rax = TSC value at which edi microseconds have elapsed. Leaves r8 alone.
tsc_deadline_us:
    mov     eax, edi
    mov     rcx, [rel g_tsc_hz]
    test    rcx, rcx
    jnz     .have_hz
    mov     rcx, 2000000000
.have_hz:
    mul     rcx
    mov     rcx, 1000000
    div     rcx
    mov     rcx, rax
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rax, rcx
    ret

; eax = 1 when the TSC has reached the deadline in rdi. Leaves r8 alone.
tsc_deadline_reached:
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, rdi
    setae   al
    movzx   eax, al
    ret

; rax = TSC frequency in Hz. Publishes g_tsc_hz and g_tsc_mhz.
timer_store_hz:
    cmp     rax, 100000000
    jae     .ok
    mov     rax, 2000000000
.ok:
    mov     [rel g_tsc_hz], rax
    add     rax, 500000
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     [rel g_tsc_mhz], rax
    ret

; void timer_init(void)
; CPUID 0x15 is crystal_hz * numerator / denominator. CPUID 0x16 is the
; base MHz when the crystal field is zero. Both are constant on this i7.
timer_init:
    push    rbx
    push    r12
    push    r13
    xor     eax, eax
    cpuid
    mov     r13d, eax
    cmp     r13d, 0x15
    jb      .fallback

    mov     eax, 0x15
    xor     ecx, ecx
    cpuid
    mov     r12d, eax                   ; denominator
    test    r12d, r12d
    jz      .leaf16
    test    ebx, ebx
    jz      .leaf16
    test    ecx, ecx
    jz      .leaf16
    mov     eax, ecx                    ; crystal Hz
    mul     rbx                         ; rdx:rax = crystal * numerator
    mov     rcx, r12
    div     rcx
    jmp     .store

.leaf16:
    cmp     r13d, 0x16
    jb      .fallback
    mov     eax, 0x16
    xor     ecx, ecx
    cpuid
    test    eax, eax
    jz      .fallback
    mov     r12d, eax
    mov     eax, r12d
    mov     ecx, 1000000
    mul     rcx                         ; rax = base MHz * 1_000_000
    jmp     .store

.fallback:
    mov     rax, 2000000000
.store:
    call    timer_store_hz
    pop     r13
    pop     r12
    pop     rbx
    ret

; uint64 timer_ns(void) -> rax = nanoseconds since boot (_start)
timer_ns:
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [rel g_boot_tsc]
    jnc     .pos
    xor     eax, eax
.pos:
    mov     rcx, 1000000000
    mul     rcx                         ; rdx:rax = delta_tsc * 1e9
    div     qword [rel g_tsc_hz]        ; rax = ns
    ret

; ============================================================================
; 5. Clean QEMU / Bochs / VirtualBox Poweroff
; ============================================================================
qemu_shutdown:
    ; QEMU PIIX4 / i440fx / q35 ACPI S5 shutdown
    mov     dx, 0x604
    mov     ax, 0x2000
    out     dx, ax

    ; Older QEMU / Bochs ACPI shutdown
    mov     dx, 0xB004
    mov     ax, 0x2000
    out     dx, ax

    ; VirtualBox ACPI shutdown
    mov     dx, 0x4004
    mov     ax, 0x3400
    out     dx, ax

    ; QEMU isa-debug-exit device (if enabled)
    mov     dx, 0x501
    xor     al, al
    out     dx, al

.halt:
    cli
    hlt
    jmp     .halt

; ============================================================================
; Read-only Lookup Tables
; ============================================================================
section .rodata

; Cyrillic U+0410..U+044F (А..Я, а..я) -> single-char ASCII translit for VGA
cyr_ascii_tbl:
    ; А Б В Г Д Е Ж З И Й К Л М Н О П Р С Т У Ф Х Ц Ч Ш Щ Ъ Ы Ь Э Ю Я
    db 'A','B','V','G','D','E','Z','Z','I','Y','K','L','M','N','O','P'
    db 'R','S','T','U','F','H','C','C','S','S',"'",'Y',"'",'E','U','A'
    ; а б в г д е ж з и й к л м н о п р с т у ф х ц ч ш щ ъ ы ь э ю я
    db 'a','b','v','g','d','e','z','z','i','y','k','l','m','n','o','p'
    db 'r','s','t','u','f','h','c','c','s','s',"'",'y',"'",'e','u','a'

; ============================================================================
; Driver State (.bss)
; ============================================================================
section .bss
alignb 8
g_tsc_hz:       resq 1
g_tsc_mhz:      resq 1
vga_row:        resd 1
vga_col:        resd 1
utf8_cp:        resd 1
utf8_rem:       resd 1
vga_attr:         resb 1
last_was_cr:      resb 1
g_serial_present: resb 1
status_text:      resb CONSOLE_STATUS_MAX
