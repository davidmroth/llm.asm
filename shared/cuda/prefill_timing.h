#ifndef PREFILL_TIMING_H
#define PREFILL_TIMING_H

#include <stdbool.h>
#include <stdint.h>

#include "decode_timing.h"

/* Mirrors prefill_timing.inc and 07-inference-api/src/moe/prefill_timing.rs. */
enum PrefillGroup {
    PREFILL_GPU_MATH,
    PREFILL_MOVE_EXPERTS,
    PREFILL_DISK,
    PREFILL_INPUT,
    PREFILL_BOOKKEEPING,
    PREFILL_OTHER,
    PREFILL_GROUP_COUNT
};

enum PrefillGpuWork {
    PREFILL_WORK_PROJECTIONS,
    PREFILL_WORK_EXPERTS,
    PREFILL_WORK_MIXING,
    PREFILL_WORK_ROUTING,
    PREFILL_WORK_LINEAR_ATTENTION,
    PREFILL_WORK_FULL_ATTENTION,
    PREFILL_WORK_SHARED_EXPERT,
    PREFILL_WORK_COUNT,
    /* Restarts the span clock without charging any work. */
    PREFILL_WORK_IDLE = PREFILL_WORK_COUNT
};

/* Three is coprime with the four-layer attention pattern. */
enum { PREFILL_CARDS = 2, PREFILL_DEFAULT_SAMPLE_EVERY = 3 };

typedef struct PrefillCardTiming {
    uint64_t group_ns[PREFILL_GROUP_COUNT];
    uint64_t gpu_ns[PREFILL_WORK_COUNT];
    uint64_t expert_bytes;
    uint64_t expert_picks;
    uint64_t cached_picks;
} PrefillCardTiming;

/* PRE1 payload. Every group_ns entry together sums to total_ns. */
typedef struct PrefillTimingReport {
    uint64_t tokens;
    uint64_t total_ns;
    uint64_t disk_read_bytes;
    uint64_t disk_measured;
    uint64_t layers;
    uint64_t sampled_layers;
    uint64_t sample_every;
    PrefillCardTiming cards[PREFILL_CARDS];
} PrefillTimingReport;

/* Mirrors MoeCard in moe_account.inc. */
typedef struct PrefillExpertAccount {
    uint64_t drive_ns, stage_ns, upload_ns, math_ns, peer_ns;
    uint64_t picks, cached_picks, uploads, bytes, faults;
} PrefillExpertAccount;

/* Nonzero while a prefill grant is timed. Assembly hooks test these first. */
extern uint8_t prefill_timing_active;
extern uint8_t prefill_timing_sampling;

/* Enables timing against the engine's per-card expert accounts. */
void prefill_timing_enable(const PrefillExpertAccount *accounts);
void prefill_timing_configure(const DecodeTimingPlatform *platform, const PrefillExpertAccount *accounts,
                              uint32_t sample_every);
uint32_t prefill_timing_parse_interval(const char *text);

/* Clears the previous request. A nonzero `skip` leaves this one untimed. */
void prefill_timing_reset(uint32_t skip);
void prefill_timing_begin_grant(uint32_t device);
/* Call after both cards drained and their expert samples were collected. */
void prefill_timing_end_grant(uint32_t tokens);

/* `site` packs a device in the low 16 bits and a value in the high 16. */
#define PREFILL_SITE(device, value) ((uint32_t)(device) | (uint32_t)(value) << 16)
void prefill_timing_enter(uint32_t site);
/* Charges a group until prefill_timing_resume restores the earlier one. */
void prefill_timing_interrupt(uint32_t site);
void prefill_timing_resume(uint32_t device);
void prefill_timing_begin_layer(uint32_t device, void *stream);
/* Charges GPU time since the previous mark to the work in `site`. */
void prefill_timing_mark(uint32_t site);
/* Call after the router fence and its prefill_timing_drained. */
void prefill_timing_routed(uint32_t device);
void prefill_timing_begin_waves(uint32_t device);
void prefill_timing_end_waves(uint32_t device);
/* Call after a fence whose expert samples were collected. */
void prefill_timing_drained(uint32_t device);

const PrefillTimingReport *prefill_timing_finish(void);

#endif
