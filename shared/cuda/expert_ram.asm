; ============================================================================
; expert_ram.asm — Host RAM residency for routed Q4 experts
;
; Single responsibility:
;   Keep likely non-VRAM expert bundles in RAM before the GPU asks for them.
;   The expert slab is mmap'd and larger than this host's RAM, so this
;   module never copies the slab. It records recent heat, skips experts that
;   already sit in VRAM, probes page residency with chunked stack-local
;   mincore buffers, and starts bounded readahead for the rest. Decode
;   ranking and probes run on the background prep thread.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "model_format.inc"
%include "expert_dma.inc"

extern sys_mmap_anon
extern sys_madvise
extern sys_mincore
extern sys_mem_available
extern ram_readahead_submit
extern expert_count_routes
extern ram_tune_load
extern ram_state_lock
extern ram_state_unlock
extern ram_resident_known
extern ram_resident_remember
extern ram_decode_prep_begin
extern ram_decode_prep_begin_prefill
extern ram_decode_prep_submit
extern ram_decode_prep_wait
extern g_expert_cache_mode
extern g_exp_host_base
extern g_exp_bundle_bytes
extern g_exp_dma_base
extern g_exp_key_to_slot
extern g_cfg_nlayers
extern g_cfg_nexp
extern g_pf_wave_total
extern g_pf_cur_layer

%define RAM_LEAVE_BYTES     0x200000000     ; leave 8 GiB unlocked
%define RAM_PREFETCH_CAP    64              ; predictions only
%define RAM_MAX_EXPERTS     512
%define RAM_VEC_CHUNK_PAGES 1024            ; 4 MiB per stack-local mincore call
%define RAM_DECAY_INTERVAL  64              ; halve layer heat every N notes
%define RAM_HEAT_SAT        0xFFFFFFFF
%define RAM_STATE_UNKNOWN   0
%define RAM_STATE_SSD       1
%define RAM_STATE_RAM       2
%define RAM_PHASE_PREFILL   0
%define RAM_PHASE_DECODE    1

section .data
align 4
global g_ram_decay_interval
global g_ram_prefetch_cap
global g_ram_lookahead
global g_ram_heat_min
g_ram_decay_interval:       dd RAM_DECAY_INTERVAL
g_ram_prefetch_cap:         dd RAM_PREFETCH_CAP
g_ram_lookahead:            dd 1
g_ram_heat_min:             dd 1

section .bss
alignb 8
global g_ram_heat
global g_ram_heat_age
global g_ram_ready
g_ram_heat:                 resq 1
g_ram_heat_age:             resq 1
g_ram_pending:              resq 1
g_ram_ready:                resb 1
g_ram_phase:                resb 1
g_ram_speculative:          resb 1
alignb 8
global g_expert_ram_prefetches
global g_ram_prefill_prefetches
global g_ram_decode_prefetches
global g_ram_prefetch_hits
global g_ram_prefetch_wasted
g_expert_ram_prefetches:    resq 1
g_ram_prefill_prefetches:   resq 1
g_ram_decode_prefetches:    resq 1
g_ram_prefetch_hits:        resq 1
g_ram_prefetch_wasted:      resq 1
g_ram_budget:               resd 1
g_ram_budget_age:           resd 1

section .text

; ----------------------------------------------------------------------------
; void expert_ram_init(void)
; Allocates the per-layer heat table and decay age array once. Disables itself
; if config exceeds the bounded stack scratch capacity.
; ----------------------------------------------------------------------------
global expert_ram_init
expert_ram_init:
    cmp     dword [rel g_expert_cache_mode], EXPERT_HOST_CACHED
    jne     .done
    cmp     byte [rel g_ram_ready], 0
    jne     .done
    cmp     dword [rel g_cfg_nlayers], 0
    je      .done
    cmp     dword [rel g_cfg_nexp], 0
    je      .done
    cmp     dword [rel g_cfg_nexp], RAM_MAX_EXPERTS
    ja      .done
    cmp     qword [rel g_exp_bundle_bytes], 0
    je      .done
    mov     eax, [rel g_cfg_nlayers]
    mov     ecx, [rel g_cfg_nexp]
    imul    rax, rcx
    shl     rax, 2                          ; heat table bytes
    mov     ecx, [rel g_cfg_nlayers]
    shl     rcx, 2                          ; per-layer decay age bytes
    lea     rdi, [rax + rcx + 4095]
    and     rdi, -4096
    push    rax
    call    sys_mmap_anon
    pop     rcx
    test    rax, rax
    js      .done
    mov     [rel g_ram_heat], rax
    add     rcx, rax
    mov     [rel g_ram_heat_age], rcx
    mov     eax, [rel g_cfg_nlayers]
    imul    eax, RAM_MAX_EXPERTS / 8
    lea     rdi, [rax + 4095]
    and     rdi, -4096
    call    sys_mmap_anon
    test    rax, rax
    js      .done
    mov     [rel g_ram_pending], rax
    sub     rsp, 8
    call    ram_tune_load
    add     rsp, 8
    cmp     dword [rel g_ram_decay_interval], 0
    jne     .ready
    mov     dword [rel g_ram_decay_interval], RAM_DECAY_INTERVAL
.ready:
    mov     byte [rel g_ram_ready], 1
.done:
    ret

; rdi = layer, esi = expert. rax = host bundle address.
ram_bundle_addr:
    mov     eax, edi
    imul    eax, [rel g_cfg_nexp]
    add     eax, esi
    imul    rax, [rel g_exp_bundle_bytes]
    add     rax, [rel g_exp_host_base]
    ret

; rdi = bundle. Returns page-aligned start in rax, byte length in rdx.
ram_page_span:
    mov     rax, rdi
    mov     rdx, [rel g_exp_bundle_bytes]
    add     rdx, rax
    add     rdx, PAGE_BYTES - 1
    and     rax, -PAGE_BYTES
    and     rdx, -PAGE_BYTES
    sub     rdx, rax
    ret

; edi = layer, esi = expert. eax = 1 when already resident in VRAM.
ram_expert_in_vram:
    mov     r10, [rel g_exp_key_to_slot]
    test    r10, r10
    jz      .no
    cmp     esi, [rel g_cfg_nexp]
    jae     .no
    mov     eax, edi
    imul    eax, [rel g_cfg_nexp]
    add     eax, esi
    cmp     dword [r10 + rax * 4], 0
    setge   al
    movzx   eax, al
    ret
.no:
    xor     eax, eax
    ret

; int expert_ram_bundle_in_ram(const void *bundle)
; Returns 1 when every page of the bundle is already in RAM.
; Probes in stack-local chunks so it is thread-safe and handles any bundle size.
global expert_ram_bundle_in_ram
expert_ram_bundle_in_ram:
    cmp     byte [rel g_ram_ready], 0
    je      .no
    push    rbx
    push    r12
    push    r13
    sub     rsp, RAM_VEC_CHUNK_PAGES + 8    ; 16B aligned
    call    ram_page_span
    mov     rbx, rax                        ; current aligned addr
    mov     r12, rdx                        ; remaining bytes
.chunk:
    test    r12, r12
    jz      .hit
    mov     r13, RAM_VEC_CHUNK_PAGES * PAGE_BYTES
    cmp     r12, r13
    cmovb   r13, r12
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, rsp
    call    sys_mincore
    test    rax, rax
    jnz     .miss
    mov     rcx, r13
    shr     rcx, 12
    mov     rsi, rsp
.page:
    test    rcx, rcx
    jz      .next_chunk
    test    byte [rsi], 1
    jz      .miss
    inc     rsi
    dec     rcx
    jmp     .page
.next_chunk:
    add     rbx, r13
    sub     r12, r13
    jmp     .chunk
.hit:
    mov     eax, 1
    jmp     .out
.miss:
    xor     eax, eax
.out:
    add     rsp, RAM_VEC_CHUNK_PAGES + 8
    pop     r13
    pop     r12
    pop     rbx
    ret
.no:
    xor     eax, eax
    ret

; rdi = bundle. Starts async 128 KiB-chunked readahead if any page is not yet
; resident. Returns 1 when a readahead was queued, 0 if already in RAM.
; Recently confirmed residents skip the mincore probe.
ram_willneed:
    push    rbx
    mov     rbx, rdi
    mov     rdi, rbx
    call    ram_resident_known
    test    eax, eax
    jnz     .already
    mov     rdi, rbx
    call    expert_ram_bundle_in_ram
    test    eax, eax
    jnz     .remember
    mov     rdi, rbx
    call    ram_page_span
    mov     rdi, rax
    mov     rsi, rdx
    ; Engine callers predate this C call and may leave the stack misaligned.
    mov     rbx, rsp
    and     rsp, -16
    call    ram_readahead_submit
    mov     rsp, rbx
    inc     qword [rel g_expert_ram_prefetches]
    cmp     byte [rel g_ram_phase], RAM_PHASE_DECODE
    jne     .prefill_count
    inc     qword [rel g_ram_decode_prefetches]
    jmp     .counted
.prefill_count:
    inc     qword [rel g_ram_prefill_prefetches]
.counted:
    mov     eax, 1
    pop     rbx
    ret
.remember:
    mov     rdi, rbx
    call    ram_resident_remember
.already:
    xor     eax, eax
    pop     rbx
    ret

; void expert_ram_begin_prefill(void)
global expert_ram_begin_prefill
expert_ram_begin_prefill:
    sub     rsp, 8
    call    ram_decode_prep_begin_prefill
    call    ram_state_lock
    mov     byte [rel g_ram_phase], RAM_PHASE_PREFILL
    call    ram_state_unlock
    add     rsp, 8
    ret

; void expert_ram_begin_decode(void)
global expert_ram_begin_decode
expert_ram_begin_decode:
    sub     rsp, 8
    call    ram_decode_prep_begin
    call    ram_state_lock
    mov     byte [rel g_ram_phase], RAM_PHASE_DECODE
    call    ram_state_unlock
    add     rsp, 8
    ret

; rdi = pending row, esi = expert. Sets the speculative bit.
ram_mark_pending:
    mov     eax, esi
    shr     eax, 3
    mov     ecx, esi
    and     ecx, 7
    mov     edx, 1
    shl     edx, cl
    or      byte [rdi + rax], dl
    ret

; rdi = pending row, esi = expert. eax = 1 if the bit was set.
ram_take_pending:
    mov     eax, esi
    shr     eax, 3
    mov     ecx, esi
    and     ecx, 7
    mov     edx, 1
    shl     edx, cl
    movzx   r9d, byte [rdi + rax]
    test    r9d, edx
    jz      .miss
    not     edx
    and     byte [rdi + rax], dl
    mov     eax, 1
    ret
.miss:
    xor     eax, eax
    ret

; edi = layer. Counts leftover speculative bits as wasted, then clears the row.
ram_retire_pending:
    mov     rsi, [rel g_ram_pending]
    test    rsi, rsi
    jz      .done
    mov     eax, edi
    imul    eax, RAM_MAX_EXPERTS / 8
    add     rsi, rax
    xor     ecx, ecx
.byte:
    cmp     ecx, RAM_MAX_EXPERTS / 8
    jae     .clear
    movzx   eax, byte [rsi + rcx]
    test    eax, eax
    jz      .next
.pop:
    mov     edx, eax
    dec     edx
    and     eax, edx
    inc     qword [rel g_ram_prefetch_wasted]
    test    eax, eax
    jnz     .pop
.next:
    inc     ecx
    jmp     .byte
.clear:
    mov     rdi, rsi
    mov     ecx, RAM_MAX_EXPERTS / 8
    xor     eax, eax
    rep     stosb
.done:
    ret

; edi = layer. Halves prior heat so stale experts fade.
ram_decay_layer:
    mov     eax, edi
    imul    eax, [rel g_cfg_nexp]
    mov     rcx, [rel g_ram_heat]
    lea     rcx, [rcx + rax * 4]
    mov     edx, [rel g_cfg_nexp]
.lp:
    test    edx, edx
    jz      .done
    shr     dword [rcx], 1
    add     rcx, 4
    dec     edx
    jmp     .lp
.done:
    ret

; edi = layer. Halves prior heat when this layer reaches g_ram_decay_interval.
ram_maybe_decay_layer:
    cmp     edi, [rel g_cfg_nlayers]
    jae     .done
    mov     rcx, [rel g_ram_heat_age]
    test    rcx, rcx
    jz      .done
    mov     eax, [rel g_ram_decay_interval]
    test    eax, eax
    jnz     .have_interval
    mov     eax, RAM_DECAY_INTERVAL
.have_interval:
    mov     edx, [rcx + rdi * 4]
    inc     edx
    cmp     edx, eax
    jae     .decay
    mov     [rcx + rdi * 4], edx
.done:
    ret
.decay:
    mov     dword [rcx + rdi * 4], 0
    jmp     ram_decay_layer

; edi = layer, rsi = heat counts for this window (saturating u32 add).
ram_add_heat:
    mov     eax, edi
    imul    eax, [rel g_cfg_nexp]
    mov     rcx, [rel g_ram_heat]
    lea     rcx, [rcx + rax * 4]
    mov     edx, [rel g_cfg_nexp]
.lp:
    test    edx, edx
    jz      .done
    mov     eax, [rsi]
    add     [rcx], eax
    jnc     .next
    mov     dword [rcx], RAM_HEAT_SAT
.next:
    add     rsi, 4
    add     rcx, 4
    dec     edx
    jmp     .lp
.done:
    ret

; uint32 expert_ram_heat_of(uint32 layer, uint32 expert)
; Returns current heat counter for (layer, expert), or 0 if unavailable.
global expert_ram_heat_of
expert_ram_heat_of:
    cmp     byte [rel g_ram_ready], 0
    je      .zero
    cmp     edi, [rel g_cfg_nlayers]
    jae     .zero
    cmp     esi, [rel g_cfg_nexp]
    jae     .zero
    mov     eax, edi
    imul    eax, [rel g_cfg_nexp]
    add     eax, esi
    mov     rcx, [rel g_ram_heat]
    mov     eax, [rcx + rax * 4]
    ret
.zero:
    xor     eax, eax
    ret

; void expert_ram_note_prefill(void)
; Records the experts named by the current prefill task table.
global expert_ram_note_prefill
expert_ram_note_prefill:
    cmp     byte [rel g_ram_ready], 0
    je      .done
    sub     rsp, RAM_MAX_EXPERTS * 4 + 8    ; 16B aligned
    call    ram_state_lock
    mov     edi, [rel g_pf_cur_layer]
    call    ram_maybe_decay_layer
    mov     rdi, rsp
    mov     esi, [rel g_cfg_nexp]
    mov     rdx, [rel g_exp_dma_base]
    add     rdx, DMA_OFF_PF_IN
    mov     ecx, [rel g_pf_wave_total]
    call    expert_count_routes
    mov     edi, [rel g_pf_cur_layer]
    mov     rsi, rsp
    call    ram_add_heat
    call    ram_state_unlock
    add     rsp, RAM_MAX_EXPERTS * 4 + 8
.done:
    ret

; void expert_ram_note_decode(uint32 layer, const uint32 *ids, uint32 topk)
global expert_ram_note_decode
expert_ram_note_decode:
    cmp     byte [rel g_ram_ready], 0
    je      .done
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13d, edx
    mov     edi, ebx
    call    ram_decode_prep_wait
    call    ram_state_lock
    mov     edi, ebx
    call    ram_maybe_decay_layer
    mov     eax, ebx
    imul    eax, [rel g_cfg_nexp]
    mov     rcx, [rel g_ram_heat]
    lea     rcx, [rcx + rax * 4]
.lp:
    test    r13d, r13d
    jz      .score
    mov     eax, [r12]
    cmp     eax, [rel g_cfg_nexp]
    jae     .next
    cmp     dword [rcx + rax * 4], RAM_HEAT_SAT
    je      .hit_pending
    inc     dword [rcx + rax * 4]
.hit_pending:
    mov     rsi, [rel g_ram_pending]
    test    rsi, rsi
    jz      .next
    push    rcx
    mov     eax, ebx
    imul    eax, RAM_MAX_EXPERTS / 8
    lea     rdi, [rsi + rax]
    mov     esi, [r12]
    call    ram_take_pending
    pop     rcx
    test    eax, eax
    jz      .next
    inc     qword [rel g_ram_prefetch_hits]
.next:
    add     r12, 4
    dec     r13d
    jmp     .lp
.score:
    mov     edi, ebx
    call    ram_retire_pending
.out:
    call    ram_state_unlock
    pop     r13
    pop     r12
    pop     rbx
.done:
    ret

; eax = guess budget in experts. Zero when RAM is tight.
; MemAvailable is cached briefly so decode does not reopen /proc/meminfo
; on every layer of every card.
ram_guess_budget:
    mov     eax, [rel g_ram_budget_age]
    test    eax, eax
    jz      .refresh
    dec     eax
    mov     [rel g_ram_budget_age], eax
    mov     eax, [rel g_ram_budget]
    mov     ecx, [rel g_ram_prefetch_cap]
    test    ecx, ecx
    jz      .cap_ready
    cmp     eax, ecx
    cmova   eax, ecx
.cap_ready:
    ret
.refresh:
    mov     edi, [rel g_ram_prefetch_cap]
    test    edi, edi
    jnz     .have_cap
    mov     edi, RAM_PREFETCH_CAP
.have_cap:
    sub     rsp, 8
    call    ram_available_budget
    add     rsp, 8
    mov     [rel g_ram_budget], eax
    mov     dword [rel g_ram_budget_age], 31
    ret

; A confirmed route will be consumed this wave. Refresh the memory limit
; and admit every unique miss that still leaves the safety reserve.
; Predictions keep the smaller cached budget.
ram_routed_budget:
    mov     edi, RAM_MAX_EXPERTS
    jmp     ram_available_budget

; edi = issue cap. Return only complete bundles above the safety reserve.
ram_available_budget:
    push    rdi
    call    sys_mem_available
    pop     rcx
    mov     rdx, RAM_LEAVE_BYTES
    sub     rax, rdx
    jbe     .none
    xor     edx, edx
    div     qword [rel g_exp_bundle_bytes]
    cmp     ecx, [rel g_cfg_nexp]
    cmova   ecx, [rel g_cfg_nexp]
    cmp     rax, rcx
    cmova   rax, rcx
    ret
.none:
    xor     eax, eax
    ret

; ecx = candidate expert, r14d = picked count, r15 = order buffer.
; eax = 1 if already chosen.
ram_already_picked:
    xor     r8d, r8d
.lp:
    cmp     r8d, r14d
    jae     .no
    cmp     [r15 + r8 * 4], ecx
    je      .yes
    inc     r8d
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; rbx = layer heat, r12d = layer, r14d = picked count, r15 = order buffer.
; eax = hottest unpicked non-VRAM expert id, or -1.
ram_best_unpicked:
    push    rbp
    xor     ecx, ecx
    mov     ebp, -1
    xor     r10d, r10d
.scan:
    cmp     ecx, [rel g_cfg_nexp]
    jae     .done
    mov     r11d, [rel g_ram_heat_min]
    test    r11d, r11d
    jnz     .have_min
    mov     r11d, 1
.have_min:
    mov     eax, [rbx + rcx * 4]
    cmp     eax, r11d
    jb      .next
    cmp     eax, r10d
    jbe     .next
    push    rcx
    push    r10
    mov     edi, r12d
    mov     esi, ecx
    call    ram_expert_in_vram
    pop     r10
    pop     rcx
    test    eax, eax
    jnz     .next
    call    ram_already_picked
    test    eax, eax
    jnz     .next
    mov     r10d, [rbx + rcx * 4]
    mov     ebp, ecx
.next:
    inc     ecx
    jmp     .scan
.done:
    mov     eax, ebp
    pop     rbp
    ret

; edi = layer, esi = budget, rdx = order buffer.
; Writes hottest non-VRAM expert ids to rdx. Returns count in eax.
ram_rank_hot:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13d, esi
    mov     r15, rdx
    xor     r14d, r14d
    mov     eax, r12d
    imul    eax, [rel g_cfg_nexp]
    mov     rbx, [rel g_ram_heat]
    lea     rbx, [rbx + rax * 4]
.pick:
    cmp     r14d, r13d
    jae     .done
    call    ram_best_unpicked
    cmp     eax, -1
    je      .done
    mov     [r15 + r14 * 4], eax
    inc     r14d
    jmp     .pick
.done:
    mov     eax, r14d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; void expert_ram_prefetch_layer(const LayerDesc *ld, uint32 layer)
; Pulls the hottest non-VRAM experts of this layer into RAM.
global expert_ram_prefetch_layer
expert_ram_prefetch_layer:
    cmp     byte [rel g_ram_ready], 0
    je      .done
    push    rbx
    push    r12
    push    r13
    sub     rsp, RAM_MAX_EXPERTS * 4        ; 3*8+8+2048 => 16B aligned
    mov     r12d, esi
    call    ram_state_lock
    call    ram_guess_budget
    test    eax, eax
    jz      .out
    mov     edi, r12d
    mov     esi, eax
    mov     rdx, rsp
    call    ram_rank_hot
    mov     r13d, eax
    xor     ebx, ebx
    mov     byte [rel g_ram_speculative], 1
.lp:
    cmp     ebx, r13d
    jae     .prefetch_done
    mov     esi, [rsp + rbx * 4]
    mov     edi, r12d
    push    rsi
    sub     rsp, 8                          ; ram_willneed calls into C
    call    ram_bundle_addr
    mov     rdi, rax
    call    ram_willneed
    add     rsp, 8
    pop     rsi
    test    eax, eax
    jz      .next_guess
    cmp     byte [rel g_ram_phase], RAM_PHASE_DECODE
    jne     .next_guess
    mov     rdi, [rel g_ram_pending]
    test    rdi, rdi
    jz      .next_guess
    mov     eax, r12d
    imul    eax, RAM_MAX_EXPERTS / 8
    add     rdi, rax
    call    ram_mark_pending
.next_guess:
    inc     ebx
    jmp     .lp
.prefetch_done:
    mov     byte [rel g_ram_speculative], 0
    jmp     .out
.out:
    call    ram_state_unlock
    add     rsp, RAM_MAX_EXPERTS * 4
    pop     r13
    pop     r12
    pop     rbx
.done:
    ret

; void expert_ram_submit_decode_prep(uint32 layer)
; Queues this layer and the lookahead window on the prep thread.
global expert_ram_submit_decode_prep
expert_ram_submit_decode_prep:
    cmp     byte [rel g_ram_ready], 0
    je      .done
    push    rbx
    mov     ebx, edi
    mov     edi, ebx
    call    ram_decode_prep_submit
    pop     rbx
.done:
    ret

; void expert_ram_wait_decode_prep(uint32 layer)
global expert_ram_wait_decode_prep
expert_ram_wait_decode_prep:
    cmp     byte [rel g_ram_ready], 0
    je      .done
    push    rbx
    mov     ebx, edi
    mov     edi, ebx
    call    ram_decode_prep_wait
    pop     rbx
.done:
    ret

; void expert_ram_prefetch_ahead(uint32 layer)
; Prefetches layers layer+1 through layer+g_ram_lookahead, stopping at nlayers.
global expert_ram_prefetch_ahead
expert_ram_prefetch_ahead:
    cmp     byte [rel g_ram_ready], 0
    je      .done
    push    rbx
    push    r12
    mov     r12d, edi
    mov     ebx, 1
.lp:
    cmp     ebx, [rel g_ram_lookahead]
    ja      .out
    mov     eax, r12d
    add     eax, ebx
    cmp     eax, [rel g_cfg_nlayers]
    jae     .out
    xor     edi, edi
    mov     esi, eax
    call    expert_ram_prefetch_layer
    inc     ebx
    jmp     .lp
.out:
    pop     r12
    pop     rbx
.done:
    ret

; void expert_ram_touch_prefill(void)
; Starts bounded SSD reads for unique routed non-VRAM experts not yet in RAM.
global expert_ram_touch_prefill
expert_ram_touch_prefill:
    cmp     byte [rel g_ram_ready], 0
    je      .done
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, RAM_MAX_EXPERTS            ; 5*8+8+512 => 16B aligned
    call    ram_state_lock
    call    ram_routed_budget
    test    eax, eax
    jz      .out
    mov     r14d, eax                       ; remaining readahead budget
    mov     rdi, rsp
    mov     ecx, RAM_MAX_EXPERTS / 8
    xor     eax, eax
    rep     stosq
    mov     r12, [rel g_exp_dma_base]
    add     r12, DMA_OFF_PF_IN
    mov     r13d, [rel g_pf_cur_layer]
    xor     ebx, ebx
    xor     r15d, r15d                      ; issued count
.lp:
    cmp     ebx, [rel g_pf_wave_total]
    jae     .out
    cmp     r15d, r14d
    jae     .out
    mov     eax, ebx
    inc     eax
    shl     rax, 4
    mov     esi, [r12 + rax]
    cmp     esi, [rel g_cfg_nexp]
    jae     .next
    cmp     byte [rsp + rsi], 0
    jne     .next
    mov     byte [rsp + rsi], 1
    push    rsi
    sub     rsp, 8
    mov     edi, r13d
    call    ram_expert_in_vram
    add     rsp, 8
    pop     rsi
    test    eax, eax
    jnz     .next
    mov     edi, r13d
    call    ram_bundle_addr
    mov     rdi, rax
    call    ram_willneed
    add     r15d, eax
.next:
    inc     ebx
    jmp     .lp
.out:
    call    ram_state_unlock
    add     rsp, RAM_MAX_EXPERTS
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.done:
    ret

; void expert_ram_touch_decode(uint32 layer, const uint32 *ids, uint32 topk)
; Starts SSD reads for routed non-VRAM experts not yet in RAM.
global expert_ram_touch_decode
expert_ram_touch_decode:
    cmp     byte [rel g_ram_ready], 0
    je      .done
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                          ; 5*8+8+8 => 16B aligned
    mov     ebx, edi
    mov     r12, rsi
    mov     r13d, edx
    call    ram_state_lock
    call    ram_guess_budget
    test    eax, eax
    jz      .out
    mov     r14d, eax
    xor     r15d, r15d
.lp:
    test    r13d, r13d
    jz      .out
    cmp     r15d, r14d
    jae     .out
    mov     esi, [r12]
    cmp     esi, [rel g_cfg_nexp]
    jae     .next
    push    rsi
    sub     rsp, 8
    mov     edi, ebx
    call    ram_expert_in_vram
    add     rsp, 8
    pop     rsi
    test    eax, eax
    jnz     .next
    mov     edi, ebx
    call    ram_bundle_addr
    mov     rdi, rax
    call    ram_willneed
    add     r15d, eax
.next:
    add     r12, 4
    dec     r13d
    jmp     .lp
.out:
    call    ram_state_unlock
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.done:
    ret

; ecx = task index. eax = 1 when that task's expert already sits in VRAM.
ram_task_in_vram:
    mov     rax, [rel g_exp_dma_base]
    lea     rax, [rax + DMA_OFF_PF_IN]
    mov     edx, ecx
    inc     edx
    shl     rdx, 4
    mov     esi, [rax + rdx]
    mov     edi, [rel g_pf_cur_layer]
    jmp     ram_expert_in_vram

; ecx = task index, rdi = state[RAM_MAX_EXPERTS].
; Probes each unique expert ID at most once and caches RAM/SSD state.
; Returns RAM_STATE_RAM or RAM_STATE_SSD in eax.
ram_task_state_cached:
    push    rbx
    push    r12
    sub     rsp, 8                          ; 2*8+8+8 => 16B aligned
    mov     r12, rdi
    mov     rax, [rel g_exp_dma_base]
    lea     rax, [rax + DMA_OFF_PF_IN]
    mov     edx, ecx
    inc     edx
    shl     rdx, 4
    mov     ebx, [rax + rdx]
    cmp     ebx, [rel g_cfg_nexp]
    jae     .ssd
    movzx   eax, byte [r12 + rbx]
    test    eax, eax
    jnz     .out
    mov     edi, [rel g_pf_cur_layer]
    mov     esi, ebx
    call    ram_bundle_addr
    mov     rdi, rax
    call    expert_ram_bundle_in_ram
    test    eax, eax
    mov     eax, RAM_STATE_SSD
    mov     edx, RAM_STATE_RAM
    cmovnz  eax, edx
    mov     [r12 + rbx], al
    jmp     .out
.ssd:
    mov     eax, RAM_STATE_SSD
.out:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; Copy task ecx onto the scratch table at r15d.
ram_take_task:
    mov     rax, [rel g_exp_dma_base]
    lea     rax, [rax + DMA_OFF_PF_IN]
    mov     edx, ecx
    inc     edx
    shl     rdx, 4
    mov     r8, [rax + rdx]
    mov     r9, [rax + rdx + 8]
    mov     rdx, [rel g_exp_dma_base]
    add     rdx, DMA_OFF_PF_WAVE
    mov     eax, r15d
    inc     eax
    shl     rax, 4
    mov     [rdx + rax], r8
    mov     [rdx + rax + 8], r9
    inc     r15d
    ret

; r13d = tail start, ebx = total, r15d = output cursor, rdi = state table,
; r12d = wanted state (RAM_STATE_RAM or RAM_STATE_SSD).
; Returns updated output cursor in r15d.
ram_emit_matching:
    push    r14
    mov     r14d, r13d
.lp:
    cmp     r14d, ebx
    jae     .done
    mov     ecx, r14d
    push    rdi
    call    ram_task_state_cached
    pop     rdi
    cmp     eax, r12d
    jne     .next
    mov     ecx, r14d
    call    ram_take_task
.next:
    inc     r14d
    jmp     .lp
.done:
    pop     r14
    ret

; void expert_ram_prefer_ram(void)
; After VRAM hits have been grouped first, put RAM-resident misses ahead of
; misses that still have to come from SSD. Each unique expert is probed once
; so the partition is always a bijection and keeps same-expert tiles together.
global expert_ram_prefer_ram
expert_ram_prefer_ram:
    cmp     byte [rel g_ram_ready], 0
    je      .done
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, RAM_MAX_EXPERTS            ; 5*8+8+512 => 16B aligned
    call    ram_state_lock
    mov     ebx, [rel g_pf_wave_total]
    test    ebx, ebx
    jz      .out
    xor     r12d, r12d
.vram:
    cmp     r12d, ebx
    jae     .out
    mov     ecx, r12d
    call    ram_task_in_vram
    test    eax, eax
    jz      .tail
    inc     r12d
    jmp     .vram
.tail:
    mov     r13d, r12d
    mov     r15d, r12d
    mov     rdi, rsp
    mov     ecx, RAM_MAX_EXPERTS / 8
    xor     eax, eax
    rep     stosq
    mov     rdi, rsp
    mov     r12d, RAM_STATE_RAM
    call    ram_emit_matching
    mov     rdi, rsp
    mov     r12d, RAM_STATE_SSD
    call    ram_emit_matching
    mov     ecx, r13d
    mov     rsi, [rel g_exp_dma_base]
.back:
    cmp     ecx, ebx
    jae     .out
    mov     eax, ecx
    inc     eax
    shl     rax, 4
    mov     r8, [rsi + DMA_OFF_PF_WAVE + rax]
    mov     r9, [rsi + DMA_OFF_PF_WAVE + rax + 8]
    mov     [rsi + DMA_OFF_PF_IN + rax], r8
    mov     [rsi + DMA_OFF_PF_IN + rax + 8], r9
    inc     ecx
    jmp     .back
.out:
    call    ram_state_unlock
    add     rsp, RAM_MAX_EXPERTS
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.done:
    ret
