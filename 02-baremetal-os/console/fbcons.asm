; ============================================================================
; os/fbcons.asm — Linear framebuffer console
;
; GRUB publishes the firmware GOP or VBE mode in the Multiboot 1 info block
; when the kernel header requests a video mode and gfxpayload=keep is set.
; This console draws an 8x16 glyph cell into that buffer. VGA text at
; 0xB8000 stays the fallback when no RGB framebuffer is published.
;
; Stolen-memory and MMIO scanout buffers are remapped strong-uncacheable.
; A write-back identity map would leave the banner sitting in the cache.
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

FB_GLYPH_W equ 8
FB_GLYPH_H equ 16
FB_COLS_MAX equ 240
FB_ROWS_MAX equ 60
FB_NO_STATUS_ROW equ 0xFFFFFFFF

section .text

extern serial_putc
extern g_mb_magic
extern g_mb_info
extern pdpt_table
extern fb_pd_spare
extern _kernel_start
extern _kernel_end

global fb_prepare
global fb_clear
global fb_emit_ascii
global fb_update_cursor
global fb_set_attr
global fb_active
global fb_status_write

; int fb_prepare(uint8 attr in dil) -> eax = 1 when the framebuffer is live
fb_prepare:
    cmp     byte [rel fb_failed], 0
    jne     .no
    cmp     byte [rel fb_active], 0
    jne     .yes
    mov     [rel fb_attr], dil
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    call    fb_try_bind
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    cmp     byte [rel fb_active], 0
    jne     .yes
    mov     byte [rel fb_failed], 1
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; void fb_set_attr(uint8 attr in dil)
fb_set_attr:
    cmp     byte [rel fb_active], 0
    jz      .ret
    call    fb_apply_attr
.ret:
    ret

; void fb_clear(uint8 attr in dil)
fb_clear:
    inc     dword [rel fb_draw_depth]
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    call    fb_apply_attr
    mov     byte [rel fb_cursor_on], 0
    mov     dword [rel fb_col], 0
    mov     dword [rel fb_row], 0
    xor     edi, edi
    xor     esi, esi
    mov     ecx, [rel fb_width]
    mov     edx, [rel fb_height]
    mov     r8d, [rel fb_bg]
    call    fb_fill_rect
    cld
    lea     rdi, [rel fb_cells]
    mov     ecx, [rel fb_rows]
    imul    ecx, ecx, FB_COLS_MAX
    movzx   eax, byte [rel fb_attr]
    shl     eax, 8
    mov     al, ' '
    rep     stosw
    call    fb_forget_status_cells
    call    fb_place_cursor
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    dec     dword [rel fb_draw_depth]
    ret

; void fb_status_write(const char *text in rdi)
; Shows text on the reserved bottom row, padded with blanks to the panel
; width. The scanout buffer is uncached and slow to write, so only the cells
; that changed are repainted.
fb_status_write:
    cmp     byte [rel fb_active], 0
    je      .ret
    cmp     dword [rel fb_status_row], FB_NO_STATUS_ROW
    je      .ret
    cmp     dword [rel fb_draw_depth], 0
    jne     .ret
    inc     dword [rel fb_draw_depth]
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    call    fb_status_unlocked
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    dec     dword [rel fb_draw_depth]
.ret:
    ret

; rdi = text.
fb_status_unlocked:
    mov     r12, rdi
    xor     r13d, r13d
    call    fb_status_cells
    mov     r14, rax
.cell:
    cmp     r13d, [rel fb_cols]
    jae     .done
    mov     al, ' '
    cmp     byte [r12], 0
    je      .have
    mov     al, [r12]
    inc     r12
.have:
    mov     ah, VGA_ATTR_STATUS
    cmp     [r14 + r13 * 2], ax
    je      .next
    mov     [r14 + r13 * 2], ax
    mov     edi, r13d
    mov     esi, [rel fb_status_row]
    call    fb_paint_cell
.next:
    inc     r13d
    jmp     .cell
.done:
    ret

; rax = first stored cell of the status row.
fb_status_cells:
    mov     eax, [rel fb_status_row]
    imul    eax, eax, FB_COLS_MAX * 2
    lea     rdx, [rel fb_cells]
    add     rax, rdx
    ret

; A full-screen fill has just erased the status row. Zeroing its stored cells
; makes the next fb_status_write repaint every one of them.
fb_forget_status_cells:
    cmp     dword [rel fb_status_row], FB_NO_STATUS_ROW
    je      .ret
    call    fb_status_cells
    mov     rdi, rax
    mov     ecx, FB_COLS_MAX
    xor     eax, eax
    cld
    rep     stosw
.ret:
    ret

; void fb_emit_ascii(uint8 al)
fb_emit_ascii:
    cmp     dword [rel fb_draw_depth], 0
    jne     .ret
    inc     dword [rel fb_draw_depth]
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    call    fb_emit_unlocked
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    dec     dword [rel fb_draw_depth]
.ret:
    ret

; void fb_update_cursor(void)
fb_update_cursor:
    cmp     dword [rel fb_draw_depth], 0
    jne     .ret
    inc     dword [rel fb_draw_depth]
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    call    fb_place_cursor
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    dec     dword [rel fb_draw_depth]
.ret:
    ret

; ----------------------------------------------------------------------------
; Probe, map, and publish the Multiboot framebuffer.
; ----------------------------------------------------------------------------
fb_try_bind:
    call    fb_load_mode
    cmp     eax, 1
    je      .geometry
    cmp     eax, 2
    je      .rejected
    lea     rdi, [rel msg_fb_absent]
    call    serial_puts
    xor     eax, eax
    ret
.rejected:
    lea     rdi, [rel msg_fb_rejected]
    call    serial_puts
    xor     eax, eax
    ret
.reject_geom:
    lea     rdi, [rel msg_fb_geom]
    call    serial_puts
    xor     eax, eax
    ret
.reject_map:
    lea     rdi, [rel msg_fb_map]
    call    serial_puts
    xor     eax, eax
    ret
.geometry:
    call    fb_choose_geometry
    test    eax, eax
    jz      .reject_geom
    call    fb_reserve_status_row
    mov     rdi, [rel fb_base]
    mov     esi, [rel fb_pitch]
    mov     eax, [rel fb_height]
    imul    rsi, rax
    call    fb_map_window
    test    eax, eax
    jz      .reject_map
    mov     dil, [rel fb_attr]
    call    fb_apply_attr
    call    fb_log_mode
    mov     rdi, [rel fb_base]
    mov     eax, [rel fb_bg]
    cmp     byte [rel fb_bpp], 24
    je      .probe24
    mov     [rdi], eax
    jmp     .probed
.probe24:
    mov     [rdi], ax
    mov     edx, eax
    shr     edx, 16
    mov     [rdi + 2], dl
.probed:
    mov     byte [rel fb_active], 1
    mov     eax, 1
    ret

fb_load_mode:
    cmp     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    jne     .absent
    mov     eax, [rel g_mb_info]
    test    eax, eax
    jz      .absent
    mov     r12, rax
    mov     eax, [r12 + MBI_FLAGS]
    test    eax, MBI_FLAG_FB
    jz      .absent
    call    fb_log_offer
    movzx   eax, byte [r12 + MBI_FB_TYPE]
    cmp     eax, FB_TYPE_RGB
    jne     .rejected
    movzx   eax, byte [r12 + MBI_FB_BPP]
    cmp     eax, 32
    je      .bpp_ok
    cmp     eax, 24
    jne     .rejected
.bpp_ok:
    mov     [rel fb_bpp], al
    mov     eax, [r12 + MBI_FB_WIDTH]
    cmp     eax, FB_GLYPH_W
    jb      .rejected
    cmp     eax, 16384
    ja      .rejected
    mov     [rel fb_width], eax
    mov     eax, [r12 + MBI_FB_HEIGHT]
    cmp     eax, FB_GLYPH_H
    jb      .rejected
    cmp     eax, 8192
    ja      .rejected
    mov     [rel fb_height], eax
    mov     eax, [r12 + MBI_FB_PITCH]
    mov     edx, [rel fb_width]
    cmp     byte [rel fb_bpp], 32
    jne     .pitch24
    test    eax, 3
    jnz     .rejected
    shl     edx, 2
    jmp     .pitch_cmp
.pitch24:
    imul    edx, edx, 3
.pitch_cmp:
    cmp     eax, edx
    jb      .rejected
    mov     [rel fb_pitch], eax
    mov     rax, [r12 + MBI_FB_ADDR]
    test    rax, rax
    jz      .rejected
    mov     [rel fb_base], rax
    mov     eax, [rel fb_height]
    mov     edi, [rel fb_pitch]
    imul    rax, rdi
    cmp     rax, 256 * 1024 * 1024
    ja      .rejected
    call    fb_load_masks
    mov     eax, 1
    ret
.absent:
    xor     eax, eax
    ret
.rejected:
    mov     eax, 2
    ret

fb_load_masks:
    mov     al, [r12 + MBI_FB_RED_POS]
    mov     [rel fb_red_pos], al
    mov     al, [r12 + MBI_FB_RED_SIZE]
    mov     [rel fb_red_size], al
    mov     al, [r12 + MBI_FB_GREEN_POS]
    mov     [rel fb_green_pos], al
    mov     al, [r12 + MBI_FB_GREEN_SIZE]
    mov     [rel fb_green_size], al
    mov     al, [r12 + MBI_FB_BLUE_POS]
    mov     [rel fb_blue_pos], al
    mov     al, [r12 + MBI_FB_BLUE_SIZE]
    mov     [rel fb_blue_size], al
    mov     al, [rel fb_red_size]
    or      al, [rel fb_green_size]
    or      al, [rel fb_blue_size]
    jnz     .ret
    mov     byte [rel fb_red_size], 8
    mov     byte [rel fb_green_size], 8
    mov     byte [rel fb_blue_size], 8
    mov     byte [rel fb_red_pos], 16
    mov     byte [rel fb_green_pos], 8
    mov     byte [rel fb_blue_pos], 0
.ret:
    ret

fb_choose_geometry:
    mov     ecx, FB_SCALE_MAX
    mov     r8d, 80
    mov     r9d, 25
.try:
    call    fb_measure_scale
    test    eax, eax
    jnz     .ok
    dec     ecx
    jnz     .try
    mov     ecx, 1
    mov     r8d, 1
    mov     r9d, 1
    call    fb_measure_scale
    test    eax, eax
    jz      .fail
.ok:
    mov     eax, 1
    ret
.fail:
    xor     eax, eax
    ret

; The bottom text row becomes the status line. Scrolling, clearing, and the
; cursor all stop at fb_rows, so taking the row out of fb_rows is enough to
; keep it still. A panel with a single row has no status line.
fb_reserve_status_row:
    mov     dword [rel fb_status_row], FB_NO_STATUS_ROW
    mov     eax, [rel fb_rows]
    cmp     eax, 2
    jb      .ret
    dec     eax
    mov     [rel fb_rows], eax
    mov     [rel fb_status_row], eax
.ret:
    ret

; ecx = scale, r8d = minimum columns, r9d = minimum rows
fb_measure_scale:
    push    rcx
    push    r8
    push    r9
    mov     eax, [rel fb_width]
    xor     edx, edx
    mov     ebx, ecx
    shl     ebx, 3
    test    ebx, ebx
    jz      .no
    div     ebx
    cmp     eax, FB_COLS_MAX
    jbe     .cols_ok
    mov     eax, FB_COLS_MAX
.cols_ok:
    cmp     eax, r8d
    jb      .no
    mov     esi, eax
    mov     eax, [rel fb_height]
    xor     edx, edx
    mov     ebx, ecx
    shl     ebx, 4
    test    ebx, ebx
    jz      .no
    div     ebx
    cmp     eax, FB_ROWS_MAX
    jbe     .rows_ok
    mov     eax, FB_ROWS_MAX
.rows_ok:
    cmp     eax, r9d
    jb      .no
    mov     [rel fb_scale], ecx
    mov     [rel fb_cols], esi
    mov     [rel fb_rows], eax
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r9
    pop     r8
    pop     rcx
    ret

; rdi = physical base, rsi = byte length. Validate, then publish UC 2 MiB pages.
fb_map_window:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    test    rsi, rsi
    jz      .fail
    mov     r14, rdi
    mov     r15, rsi
    mov     byte [rel fb_map_pass], 0
    mov     dword [rel fb_pd_slot], 0xFFFFFFFF
    mov     dword [rel fb_pd_slot + 4], 0xFFFFFFFF
    call    fb_walk_pages
    test    eax, eax
    jz      .fail
    mov     byte [rel fb_map_pass], 1
    mov     dword [rel fb_spares_used], 0
    call    fb_walk_pages
    test    eax, eax
    jz      .fail
    mov     rax, cr3
    mov     cr3, rax
    mov     eax, 1
    jmp     .out
.fail:
    xor     eax, eax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

fb_walk_pages:
    mov     r8, r14
    and     r8, 0xFFFFFFFFFFE00000
    mov     r9, r14
    add     r9, r15
.loop:
    cmp     r8, r9
    jae     .done
    push    r8
    push    r9
    call    fb_consider_page
    pop     r9
    pop     r8
    test    eax, eax
    jz      .fail
    add     r8, 0x200000
    jmp     .loop
.done:
    mov     eax, 1
    ret
.fail:
    xor     eax, eax
    ret

fb_consider_page:
    mov     rdi, r8
    call    fb_page_ok
    test    eax, eax
    jz      .no
    mov     rcx, r8
    shr     rcx, 30
    cmp     rcx, 512
    jae     .no
    lea     rdx, [rel pdpt_table]
    mov     rax, [rdx + rcx * 8]
    test    al, 1
    jnz     .have
    cmp     byte [rel fb_map_pass], 0
    jne     .alloc
    mov     edi, ecx
    call    fb_record_pd
    test    eax, eax
    jz      .no
    jmp     .yes
.alloc:
    call    fb_prepare_pd
    test    eax, eax
    jz      .no
    jmp     .write
.have:
    cmp     byte [rel fb_map_pass], 0
    je      .yes
    and     rax, 0xFFFFFFFFFFFFF000
    mov     rbx, rax
.write:
    call    fb_write_pde
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; rdi = 2 MiB page. eax = 1 when the page is safe to mark uncacheable.
fb_page_ok:
    cmp     rdi, 0x200000
    jb      .no
    mov     rax, rdi
    add     rax, 0x200000
    mov     rcx, _kernel_start
    mov     rdx, _kernel_end
    cmp     rdi, rdx
    jae     .kernel_clear
    cmp     rax, rcx
    jbe     .kernel_clear
    jmp     .no
.kernel_clear:
    mov     rcx, 0xFEC00000
    mov     rdx, 0x100000000
    cmp     rdi, rdx
    jae     .yes
    cmp     rax, rcx
    jbe     .yes
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; edi = missing PDPT index. Remember at most two distinct 1 GiB windows.
fb_record_pd:
    mov     eax, [rel fb_pd_slot]
    cmp     eax, edi
    je      .ok
    cmp     eax, 0xFFFFFFFF
    jne     .second
    mov     [rel fb_pd_slot], edi
    jmp     .ok
.second:
    mov     eax, [rel fb_pd_slot + 4]
    cmp     eax, edi
    je      .ok
    cmp     eax, 0xFFFFFFFF
    jne     .no
    mov     [rel fb_pd_slot + 4], edi
.ok:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ecx = PDPT index. rbx = page directory. Preserves r8.
fb_prepare_pd:
    push    r8
    lea     rdx, [rel pdpt_table]
    mov     rax, [rdx + rcx * 8]
    test    al, 1
    jz      .alloc
    and     rax, 0xFFFFFFFFFFFFF000
    mov     rbx, rax
    mov     eax, 1
    pop     r8
    ret
.alloc:
    mov     eax, [rel fb_spares_used]
    cmp     eax, 2
    jae     .fail
    lea     rbx, [rel fb_pd_spare]
    shl     rax, 12
    add     rbx, rax
    inc     dword [rel fb_spares_used]
    mov     rax, rbx
    or      rax, 3
    mov     [rdx + rcx * 8], rax
    mov     eax, 1
    pop     r8
    ret
.fail:
    xor     eax, eax
    pop     r8
    ret

; r8 = 2 MiB page, rbx = page directory
fb_write_pde:
    push    r8
    mov     rax, r8
    shr     rax, 21
    and     eax, 511
    mov     rcx, rax
    mov     rax, r8
    or      rax, 0x9B
    mov     [rbx + rcx * 8], rax
    pop     r8
    ret

; ----------------------------------------------------------------------------
; Glyph cells
; ----------------------------------------------------------------------------
fb_emit_unlocked:
    cmp     al, 10
    je      .newline
    cmp     al, 13
    je      .cr
    cmp     al, 8
    je      .bs
    cmp     al, 9
    je      .tab
    cmp     al, 0x20
    jb      .ret
    cmp     al, 0x7E
    jbe     .glyph
    mov     al, '?'
.glyph:
    call    fb_store_cell
    mov     eax, [rel fb_col]
    inc     eax
    cmp     eax, [rel fb_cols]
    jb      .store_col
    mov     dword [rel fb_col], 0
    jmp     .advance_row
.store_col:
    mov     [rel fb_col], eax
    ret
.cr:
    mov     dword [rel fb_col], 0
    ret
.bs:
    mov     eax, [rel fb_col]
    test    eax, eax
    jz      .ret
    dec     eax
    mov     [rel fb_col], eax
    mov     al, ' '
    call    fb_store_cell
    ret
.newline:
    mov     dword [rel fb_col], 0
.advance_row:
    mov     eax, [rel fb_row]
    inc     eax
    cmp     eax, [rel fb_rows]
    jb      .store_row
    call    fb_scroll
    ret
.store_row:
    mov     [rel fb_row], eax
.ret:
    ret
.tab:
    mov     al, ' '
    call    fb_emit_unlocked
    mov     eax, [rel fb_col]
    test    eax, 3
    jnz     .tab
    ret

fb_store_cell:
    mov     edi, [rel fb_col]
    mov     esi, [rel fb_row]
    mov     ecx, esi
    imul    ecx, ecx, FB_COLS_MAX
    add     ecx, edi
    lea     rdx, [rel fb_cells]
    mov     [rdx + rcx * 2], al
    mov     bl, [rel fb_attr]
    mov     [rdx + rcx * 2 + 1], bl
    jmp     fb_redraw_cell

fb_scroll:
    call    fb_hide_cursor
    cld
    mov     ecx, [rel fb_rows]
    dec     ecx
    imul    ecx, ecx, FB_COLS_MAX
    lea     rsi, [rel fb_cells]
    add     rsi, FB_COLS_MAX * 2
    lea     rdi, [rel fb_cells]
    rep     movsw
    mov     eax, [rel fb_rows]
    dec     eax
    imul    eax, eax, FB_COLS_MAX
    lea     rdi, [rel fb_cells]
    lea     rdi, [rdi + rax * 2]
    movzx   eax, byte [rel fb_attr]
    shl     eax, 8
    mov     al, ' '
    mov     ecx, FB_COLS_MAX
    rep     stosw
    call    fb_scroll_pixels
    mov     eax, [rel fb_rows]
    dec     eax
    mov     [rel fb_row], eax
    ret

fb_scroll_pixels:
    mov     eax, [rel fb_scale]
    shl     eax, 4
    mov     r8d, eax
    mov     eax, [rel fb_pitch]
    mov     r10, rax
    imul    r10, r8
    mov     ecx, [rel fb_rows]
    dec     ecx
    mov     r11, r10
    imul    r11, rcx
    cld
    mov     rsi, [rel fb_base]
    add     rsi, r10
    mov     rdi, [rel fb_base]
    mov     rcx, r11
    shr     rcx, 2
    rep     movsd
    mov     eax, [rel fb_rows]
    dec     eax
    imul    eax, r8d
    xor     edi, edi
    mov     esi, eax
    mov     eax, [rel fb_cols]
    shl     eax, 3
    imul    eax, [rel fb_scale]
    mov     ecx, eax
    mov     edx, r8d
    mov     r8d, [rel fb_bg]
    jmp     fb_fill_rect

fb_place_cursor:
    call    fb_hide_cursor
    mov     eax, [rel fb_col]
    mov     [rel fb_cur_col], eax
    mov     eax, [rel fb_row]
    mov     [rel fb_cur_row], eax
    mov     edi, [rel fb_cur_col]
    mov     esi, [rel fb_cur_row]
    call    fb_paint_cursor
    mov     byte [rel fb_cursor_on], 1
    ret

fb_hide_cursor:
    cmp     byte [rel fb_cursor_on], 0
    jz      .ret
    mov     edi, [rel fb_cur_col]
    mov     esi, [rel fb_cur_row]
    call    fb_redraw_cell
    mov     byte [rel fb_cursor_on], 0
.ret:
    ret

; edi = column, esi = row. Underline uses the cell's foreground color.
fb_paint_cursor:
    push    rdi
    push    rsi
    mov     eax, esi
    imul    eax, eax, FB_COLS_MAX
    add     eax, edi
    lea     rdx, [rel fb_cells]
    mov     dil, [rdx + rax * 2 + 1]
    call    fb_pack_index
    mov     r8d, eax
    pop     rsi
    pop     rdi
    mov     eax, [rel fb_scale]
    mov     ecx, edi
    shl     ecx, 3
    imul    ecx, eax
    mov     r9d, ecx
    mov     ecx, esi
    shl     ecx, 4
    imul    ecx, eax
    imul    edx, eax, 15
    add     ecx, edx
    mov     esi, ecx
    mov     edi, r9d
    mov     ecx, eax
    shl     ecx, 3
    mov     edx, eax
    jmp     fb_fill_rect

; edi = column, esi = text row. Redraws the stored cell with no cursor bar.
fb_redraw_cell:
    cmp     edi, [rel fb_cols]
    jae     .ret
    cmp     esi, [rel fb_rows]
    jae     .ret
    jmp     fb_paint_cell
.ret:
    ret

; edi = column, esi = row, both already known to be on the panel.
fb_paint_cell:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13d, esi
    mov     eax, esi
    imul    eax, eax, FB_COLS_MAX
    add     eax, edi
    lea     rbx, [rel fb_cells]
    movzx   eax, word [rbx + rax * 2]
    mov     r14d, eax
    shr     eax, 8
    mov     dil, al
    call    fb_pack_pair
    movzx   eax, r14b
    cmp     al, 0x20
    jb      .space
    cmp     al, 0x7E
    ja      .question
    sub     al, 0x20
    jmp     .indexed
.question:
    mov     al, '?' - ' '
    jmp     .indexed
.space:
    xor     eax, eax
.indexed:
    imul    eax, eax, FB_GLYPH_H
    lea     rbx, [rel font8x16]
    add     rbx, rax
    mov     eax, [rel fb_scale]
    mov     r15d, eax
    mov     eax, r12d
    shl     eax, 3
    imul    eax, r15d
    mov     r12d, eax
    mov     eax, r13d
    shl     eax, 4
    imul    eax, r15d
    mov     r13d, eax
    xor     r14d, r14d
.row:
    cmp     r14d, FB_GLYPH_H
    jae     .out
    movzx   r11d, byte [rbx + r14]
    xor     r10d, r10d
.col:
    cmp     r10d, FB_GLYPH_W
    jae     .next_row
    mov     eax, [rel fb_draw_bg]
    test    r11b, 0x80
    jz      .color
    mov     eax, [rel fb_draw_fg]
.color:
    mov     r8d, eax
    mov     eax, r10d
    imul    eax, r15d
    add     eax, r12d
    mov     edi, eax
    mov     eax, r14d
    imul    eax, r15d
    add     eax, r13d
    mov     esi, eax
    mov     ecx, r15d
    mov     edx, r15d
    shl     r11b, 1
    push    r10
    push    r11
    call    fb_fill_rect
    pop     r11
    pop     r10
    inc     r10d
    jmp     .col
.next_row:
    inc     r14d
    jmp     .row
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; edi = x, esi = y, ecx = width, edx = height, r8d = pixel
fb_fill_rect:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, ecx
    mov     ebx, edx
    test    r14d, r14d
    jz      .out
    test    ebx, ebx
    jz      .out
    cmp     r12d, [rel fb_width]
    jae     .out
    cmp     r13d, [rel fb_height]
    jae     .out
    mov     eax, r12d
    add     eax, r14d
    cmp     eax, [rel fb_width]
    jbe     .width_ok
    mov     r14d, [rel fb_width]
    sub     r14d, r12d
.width_ok:
    mov     eax, r13d
    add     eax, ebx
    cmp     eax, [rel fb_height]
    jbe     .height_ok
    mov     ebx, [rel fb_height]
    sub     ebx, r13d
.height_ok:
    cld
.scan:
    mov     eax, r13d
    mov     r9d, [rel fb_pitch]
    imul    rax, r9
    mov     r10, [rel fb_base]
    add     r10, rax
    mov     eax, r12d
    cmp     byte [rel fb_bpp], 24
    je      .offset24
    shl     rax, 2
    jmp     .offset_ok
.offset24:
    imul    eax, eax, 3
.offset_ok:
    add     r10, rax
    cmp     byte [rel fb_bpp], 24
    je      .pix24
    mov     eax, r8d
    mov     ecx, r14d
    mov     rdi, r10
    rep     stosd
    jmp     .next_scan
.pix24:
    mov     eax, r8d
    mov     ecx, r14d
.pix24_one:
    mov     [r10], ax
    mov     edx, eax
    shr     edx, 16
    mov     [r10 + 2], dl
    add     r10, 3
    dec     ecx
    jnz     .pix24_one
.next_scan:
    inc     r13d
    dec     ebx
    jnz     .scan
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

fb_apply_attr:
    mov     [rel fb_attr], dil
    call    fb_pack_pair
    mov     eax, [rel fb_draw_fg]
    mov     [rel fb_fg], eax
    mov     eax, [rel fb_draw_bg]
    mov     [rel fb_bg], eax
    ret

; dil = VGA attribute. Writes fb_draw_fg and fb_draw_bg.
fb_pack_pair:
    push    rbx
    mov     bl, dil
    and     dil, 0x0F
    call    fb_pack_index
    mov     [rel fb_draw_fg], eax
    mov     dil, bl
    shr     dil, 4
    call    fb_pack_index
    mov     [rel fb_draw_bg], eax
    pop     rbx
    ret

; dil = palette index 0..15. eax = framebuffer pixel.
fb_pack_index:
    movzx   eax, dil
    and     eax, 15
    lea     rdx, [rel vga_palette]
    mov     esi, [rdx + rax * 4]
    mov     eax, esi
    shr     eax, 16
    and     eax, 0xFF
    mov     cl, [rel fb_red_size]
    call    fb_fit_channel
    mov     cl, [rel fb_red_pos]
    shl     eax, cl
    mov     edi, eax
    mov     eax, esi
    shr     eax, 8
    and     eax, 0xFF
    mov     cl, [rel fb_green_size]
    call    fb_fit_channel
    mov     cl, [rel fb_green_pos]
    shl     eax, cl
    or      edi, eax
    mov     eax, esi
    and     eax, 0xFF
    mov     cl, [rel fb_blue_size]
    call    fb_fit_channel
    mov     cl, [rel fb_blue_pos]
    shl     eax, cl
    or      eax, edi
    ret

; eax = 8-bit channel, cl = mask width. Shrinks the channel to that width.
fb_fit_channel:
    cmp     cl, 8
    jae     .full
    mov     ch, 8
    sub     ch, cl
    mov     cl, ch
    shr     eax, cl
.full:
    ret

fb_log_offer:
    push    r12
    lea     rdi, [rel msg_fb_offer]
    call    serial_puts
    movzx   edi, byte [r12 + MBI_FB_TYPE]
    call    serial_u32
    mov     al, ' '
    call    serial_putc
    movzx   edi, byte [r12 + MBI_FB_BPP]
    call    serial_u32
    mov     al, ' '
    call    serial_putc
    mov     edi, [r12 + MBI_FB_WIDTH]
    call    serial_u32
    mov     al, 'x'
    call    serial_putc
    mov     edi, [r12 + MBI_FB_HEIGHT]
    call    serial_u32
    mov     al, ' '
    call    serial_putc
    mov     edi, [r12 + MBI_FB_PITCH]
    call    serial_u32
    mov     al, ' '
    call    serial_putc
    mov     rdi, [r12 + MBI_FB_ADDR]
    call    serial_hex64
    mov     al, 10
    call    serial_putc
    pop     r12
    ret

fb_log_mode:
    lea     rdi, [rel msg_fb]
    call    serial_puts
    mov     edi, [rel fb_width]
    call    serial_u32
    mov     al, 'x'
    call    serial_putc
    mov     edi, [rel fb_height]
    call    serial_u32
    mov     al, 'x'
    call    serial_putc
    movzx   edi, byte [rel fb_bpp]
    call    serial_u32
    lea     rdi, [rel msg_fb_scale]
    call    serial_puts
    mov     edi, [rel fb_scale]
    call    serial_u32
    mov     al, 10
    call    serial_putc
    ret

serial_puts:
    push    rbx
    mov     rbx, rdi
.next:
    mov     al, [rbx]
    test    al, al
    jz      .done
    call    serial_putc
    inc     rbx
    jmp     .next
.done:
    pop     rbx
    ret

serial_hex64:
    push    rbx
    push    rcx
    mov     rbx, rdi
    mov     al, '0'
    call    serial_putc
    mov     al, 'x'
    call    serial_putc
    mov     ecx, 60
.next:
    mov     rax, rbx
    shr     rax, cl
    and     eax, 0x0F
    cmp     al, 10
    jb      .digit
    add     al, 'a' - 10
    jmp     .emit
.digit:
    add     al, '0'
.emit:
    call    serial_putc
    sub     ecx, 4
    jns     .next
    pop     rcx
    pop     rbx
    ret

serial_u32:
    push    rbx
    push    rcx
    push    rdx
    mov     eax, edi
    lea     rbx, [rel fb_numbuf + 10]
    mov     byte [rbx], 0
    mov     ecx, 10
.digit:
    xor     edx, edx
    div     ecx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    eax, eax
    jnz     .digit
    mov     rdi, rbx
    call    serial_puts
    pop     rdx
    pop     rcx
    pop     rbx
    ret

; ============================================================================
section .rodata
align 16
vga_palette:
    dd 0x00000000, 0x000000AA, 0x0000AA00, 0x0000AAAA
    dd 0x00AA0000, 0x00AA00AA, 0x00AA5500, 0x00AAAAAA
    dd 0x00555555, 0x005555FF, 0x0055FF55, 0x0055FFFF
    dd 0x00FF5555, 0x00FF55FF, 0x00FFFF55, 0x00FFFFFF

msg_fb:         db "framebuffer ", 0
msg_fb_scale:   db " scale ", 0
msg_fb_offer:   db "framebuffer offer ", 0
msg_fb_absent:  db "framebuffer absent", 10, 0
msg_fb_rejected: db "framebuffer rejected", 10, 0
msg_fb_geom:    db "framebuffer geometry failed", 10, 0
msg_fb_map:     db "framebuffer map failed", 10, 0

%include "font8x16.inc"

; ============================================================================
section .bss
alignb 8
fb_base:        resq 1
fb_pitch:       resd 1
fb_width:       resd 1
fb_height:      resd 1
fb_scale:       resd 1
fb_cols:        resd 1
fb_rows:        resd 1
fb_fg:          resd 1
fb_bg:          resd 1
fb_draw_fg:     resd 1
fb_draw_bg:     resd 1
fb_col:         resd 1
fb_row:         resd 1
fb_cur_col:     resd 1
fb_cur_row:     resd 1
fb_draw_depth:  resd 1
fb_status_row:  resd 1
fb_spares_used: resd 1
fb_pd_slot:     resd 2

fb_active:      resb 1
fb_bpp:         resb 1
fb_failed:      resb 1
fb_cursor_on:   resb 1
fb_map_pass:    resb 1
fb_attr:        resb 1
fb_red_pos:     resb 1
fb_red_size:    resb 1
fb_green_pos:   resb 1
fb_green_size:  resb 1
fb_blue_pos:    resb 1
fb_blue_size:   resb 1
fb_numbuf:      resb 16

alignb 8
fb_cells:       resb FB_COLS_MAX * FB_ROWS_MAX * 2
