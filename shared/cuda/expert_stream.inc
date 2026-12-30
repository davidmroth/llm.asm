; Double-buffered, batch-fenced async expert upload overlap for the GPU-only
; cache. Splits the existing 16-slot pinned staging ring into two 8-slot banks
; paired with alternating task-table buffers (DMA_OFF_PF_WAVE and
; DMA_OFF_PF_MISSES). Bank k+1 uploads on g_exp_copy_stream while g_stream
; executes bank k (or the resident wave), with one CUDA event per batch instead
; of one per expert.
;
; Included inside expert_cache.asm's device-swapped block so each GPU owns an
; independent copy stream, event pair, and batch cursor.

%define STREAM_BANKS        2
%define STREAM_BANK_SLOTS   (EXP_STAGE_RING / STREAM_BANKS)

section .bss
alignb 8
stream_copy_ev:         resq STREAM_BANKS
stream_tbl_ev:          resq STREAM_BANKS
stream_resident_tiles:  resd 1
stream_resident_count:  resd 1
stream_layer_distinct:  resd 1
stream_miss_seq:        resd 1
stream_copy_armed:      resb 1
stream_tbl_armed:       resb 1
global stream_active_bank
stream_active_bank:     resb 1
stream_pad:             resb 5

section .text

; Ensure the copy stream and the four per-bank reuse events exist.
stream_ensure_events:
    push    rbx
    call    expert_ensure_copy_stream
    cmp     qword [rel stream_copy_ev], 0
    jne     .ready
    xor     ebx, ebx
.create_copy:
    lea     rdi, [rel stream_copy_ev]
    lea     rdi, [rdi + rbx*8]
    mov     esi, 2              ; CU_EVENT_DISABLE_TIMING
    call    cuEventCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_event]
    call    cuda_check_or_die
    inc     ebx
    cmp     ebx, STREAM_BANKS
    jb      .create_copy
    xor     ebx, ebx
.create_tbl:
    lea     rdi, [rel stream_tbl_ev]
    lea     rdi, [rdi + rbx*8]
    mov     esi, 2
    call    cuEventCreate wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_event]
    call    cuda_check_or_die
    inc     ebx
    cmp     ebx, STREAM_BANKS
    jb      .create_tbl
.ready:
    pop     rbx
    ret

; Wait for the previous layer's copy and table events, then reset streaming
; state. Clearing the armed flags first lets the CPU refill a pinned bank
; while the copy stream is still reading it.
stream_reset_layer:
    push    rbx
    xor     ebx, ebx
.bank:
    mov     cl, bl
    mov     eax, 1
    shl     al, cl
    test    byte [rel stream_copy_armed], al
    jz      .table
    lea     rdx, [rel stream_copy_ev]
    mov     rdi, [rdx + rbx*8]
    call    prefill_yield_event
    mov     edi, eax
    lea     rsi, [rel op_copy_sync_ev]
    call    cuda_check_or_die
.table:
    mov     cl, bl
    mov     eax, 1
    shl     al, cl
    test    byte [rel stream_tbl_armed], al
    jz      .next
    lea     rdx, [rel stream_tbl_ev]
    mov     rdi, [rdx + rbx*8]
    call    prefill_yield_event
    mov     edi, eax
    lea     rsi, [rel op_copy_sync_ev]
    call    cuda_check_or_die
.next:
    inc     ebx
    cmp     ebx, STREAM_BANKS
    jb      .bank
    mov     dword [rel stream_resident_tiles], -1
    mov     dword [rel stream_resident_count], 0
    mov     dword [rel stream_layer_distinct], 0
    mov     dword [rel stream_miss_seq], 0
    mov     byte [rel stream_copy_armed], 0
    mov     byte [rel stream_tbl_armed], 0
    mov     byte [rel stream_active_bank], 0
    pop     rbx
    ret

; edi = bank (0 or 1). Waits only for prior DMA/table reads from that bank
; (yielding pf_mutex under dual-GPU layered prefill) and routes uploads to
; g_exp_copy_stream.
stream_begin_batch:
    push    rbx
    mov     ebx, edi
    and     ebx, STREAM_BANKS - 1
    call    stream_ensure_events
    mov     [rel stream_active_bank], bl
    mov     rax, [rel g_exp_copy_stream]
    mov     [rel g_exp_upload_stream], rax

    mov     cl, bl
    mov     eax, 1
    shl     al, cl
    test    byte [rel stream_copy_armed], al
    jz      .check_tbl
    lea     rdx, [rel stream_copy_ev]
    mov     rdi, [rdx + rbx*8]
    call    prefill_yield_event
    mov     edi, eax
    lea     rsi, [rel op_copy_sync_ev]
    call    cuda_check_or_die
    mov     cl, bl
    mov     eax, 1
    shl     al, cl
    not     al
    and     byte [rel stream_copy_armed], al

.check_tbl:
    mov     cl, bl
    mov     eax, 1
    shl     al, cl
    test    byte [rel stream_tbl_armed], al
    jz      .done
    lea     rdx, [rel stream_tbl_ev]
    mov     rdi, [rdx + rbx*8]
    call    prefill_yield_event
    mov     edi, eax
    lea     rsi, [rel op_copy_sync_ev]
    call    cuda_check_or_die
    mov     cl, bl
    mov     eax, 1
    shl     al, cl
    not     al
    and     byte [rel stream_tbl_armed], al
.done:
    pop     rbx
    ret

; edi = bank (0 or 1), esi = uploaded expert count in this batch.
; Records one event covering all experts in the batch on g_exp_copy_stream and
; orders g_stream behind it without blocking the CPU.
stream_finish_batch:
    mov     qword [rel g_exp_upload_stream], 0
    test    esi, esi
    jz      .done
    push    rbx
    mov     ebx, edi
    and     ebx, STREAM_BANKS - 1
    lea     rax, [rel stream_copy_ev]
    mov     rdi, [rax + rbx*8]
    mov     rsi, [rel g_exp_copy_stream]
    call    cuEventRecord wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_record]
    call    cuda_check_or_die
    mov     cl, bl
    mov     eax, 1
    shl     al, cl
    or      byte [rel stream_copy_armed], al

    lea     rax, [rel stream_copy_ev]
    mov     rsi, [rax + rbx*8]
    mov     rdi, [rel g_stream]
    xor     edx, edx
    call    cuStreamWaitEvent wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_wait]
    call    cuda_check_or_die
    pop     rbx
.done:
    ret

; edi = bank (0 or 1). Records completion of the task-table HtoD copy on
; g_stream so the CPU knows when it may safely refill this bank's host table.
stream_record_table:
    push    rbx
    mov     ebx, edi
    and     ebx, STREAM_BANKS - 1
    call    stream_ensure_events
    lea     rax, [rel stream_tbl_ev]
    mov     rdi, [rax + rbx*8]
    mov     rsi, [rel g_stream]
    call    cuEventRecord wrt ..plt
    mov     edi, eax
    lea     rsi, [rel op_copy_record]
    call    cuda_check_or_die
    mov     cl, bl
    mov     eax, 1
    shl     al, cl
    or      byte [rel stream_tbl_armed], al
    pop     rbx
    ret

; r13d = per-batch index (0..STREAM_BANK_SLOTS-1). Returns r10d = slot in the
; 16-entry pinned staging ring.
stream_ring_slot:
    movzx   r10d, byte [rel stream_active_bank]
    shl     r10d, 3             ; bank * STREAM_BANK_SLOTS (8)
    add     r10d, r13d
    ret
