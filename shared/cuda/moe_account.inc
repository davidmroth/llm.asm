; Hardware-independent wire layout. Phase-major, then physical device.
struc MoeCard
    .drive_ns: resq 1
    .stage_ns: resq 1
    .upload_ns: resq 1
    .math_ns: resq 1
    .peer_ns: resq 1
    .picks: resq 1
    .cached_picks: resq 1
    .uploads: resq 1
    .bytes: resq 1
    .faults: resq 1
endstruc

%define MOE_READ 0
%define MOE_WRITE (2 * MoeCard_size)
%define MOE_KEYS (48 * 512)
%define MOE_BYTES (4 * MoeCard_size + MOE_KEYS * 4)
%define MOE_EVICT_BYTES (MOE_KEYS * 4)

%ifndef MOE_IMPLEMENTATION
extern moe_enabled, moe_invalid, moe_reply, moe_reset
extern moe_evictions, moe_evict_total, moe_record_eviction
extern moe_begin, moe_end, moe_switch, moe_parallel, moe_window_wait
extern moe_gpu_start, moe_gpu_end, moe_collect, moe_fence_listeners
extern moe_stage_begin, moe_stage_end, moe_stage_helper_faults
extern moe_prefill_routes, moe_decode_routes
%endif
