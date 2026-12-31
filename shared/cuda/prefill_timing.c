#include "prefill_timing.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(PrefillTimingReport) == 312, "PRE1 payload size");
_Static_assert(sizeof(PrefillExpertAccount) == 80, "MoeCard layout");

enum { MARK_CAPACITY = 64, WAVE_PHASE = PREFILL_GROUP_COUNT };

typedef struct CardClock {
    void *marks[MARK_CAPACITY];
    uint8_t work[MARK_CAPACITY];
    uint32_t mark_count;
    void *stream;
    uint32_t phase;
    uint32_t interrupted;
    uint64_t wave_ns;
    PrefillExpertAccount settled;
    uint32_t visits;
    bool sampling;
    bool waves_sampled;
} CardClock;

typedef struct PrefillTimer {
    DecodeTimingPlatform platform;
    const PrefillExpertAccount *accounts;
    PrefillTimingReport report;
    CardClock cards[PREFILL_CARDS];
    uint64_t marked_ns;
    uint64_t disk_bytes;
    uint32_t sample_every;
    uint32_t rotation;
    uint32_t owner;
    bool enabled, skipped, disk_known, sampling_failed;
} PrefillTimer;

uint8_t prefill_timing_active;
uint8_t prefill_timing_sampling;
static PrefillTimer timer;

uint32_t prefill_timing_parse_interval(const char *text)
{
    return decode_timing_parse_interval_or(text, PREFILL_DEFAULT_SAMPLE_EVERY);
}

void prefill_timing_enable(const PrefillExpertAccount *accounts)
{
    prefill_timing_configure(decode_timing_system_platform(), accounts,
                             prefill_timing_parse_interval(getenv("ASM_PREFILL_SAMPLE_EVERY")));
}

void prefill_timing_configure(const DecodeTimingPlatform *platform, const PrefillExpertAccount *accounts,
                              uint32_t sample_every)
{
    memset(&timer, 0, sizeof timer);
    timer.platform = *platform;
    timer.accounts = accounts;
    timer.sample_every = sample_every;
    timer.enabled = true;
    prefill_timing_reset(0);
}

void prefill_timing_reset(uint32_t skip)
{
    timer.skipped = skip != 0;
    memset(&timer.report, 0, sizeof timer.report);
    timer.report.sample_every = timer.sample_every;
    timer.disk_known = true;
    timer.sampling_failed = false;
    prefill_timing_active = prefill_timing_sampling = 0;
    for (int i = 0; i < PREFILL_CARDS; i++) {
        timer.cards[i].mark_count = 0;
        timer.cards[i].wave_ns = 0;
        timer.cards[i].sampling = false;
    }
}

static uint32_t device_of(uint32_t site) { return site & 1; }
static uint32_t value_of(uint32_t site) { return site >> 16; }
static uint64_t lesser(uint64_t a, uint64_t b) { return a < b ? a : b; }

static void charge(uint32_t device, uint32_t group, uint64_t ns)
{
    timer.report.cards[device].group_ns[group] += ns;
    timer.report.total_ns += ns;
}

/* One wall clock follows the card that acted last, so groups never overlap. */
static void advance(uint32_t device)
{
    uint64_t now = timer.platform.now_ns();
    CardClock *clock = &timer.cards[timer.owner];
    if (now > timer.marked_ns) {
        uint64_t elapsed = now - timer.marked_ns;
        if (clock->phase == WAVE_PHASE)
            clock->wave_ns += elapsed;
        else
            charge(timer.owner, clock->phase, elapsed);
        timer.marked_ns = now;
    }
    timer.owner = device;
}

static void set_phase(uint32_t device, uint32_t phase)
{
    advance(device);
    timer.cards[device].phase = phase;
}

/* Expert math overlaps staging on the host. Credit the measured GPU time
 * first, then disk stalls, and the rest to moving experts or bookkeeping. */
static void settle_waves(uint32_t device)
{
    CardClock *clock = &timer.cards[device];
    const PrefillExpertAccount *now = &timer.accounts[device];
    uint64_t gpu = now->math_ns - clock->settled.math_ns;
    uint64_t rest = clock->wave_ns;
    uint64_t math = lesser(gpu, rest);
    charge(device, PREFILL_GPU_MATH, math);
    rest -= math;
    uint64_t disk = lesser(now->drive_ns - clock->settled.drive_ns, rest);
    charge(device, PREFILL_DISK, disk);
    rest -= disk;
    bool moved = now->uploads > clock->settled.uploads;
    charge(device, moved ? PREFILL_MOVE_EXPERTS : PREFILL_BOOKKEEPING, rest);
    if (clock->waves_sampled)
        timer.report.cards[device].gpu_ns[PREFILL_WORK_EXPERTS] += gpu;
    clock->waves_sampled = false;
    clock->wave_ns = 0;
    clock->settled = *now;
}

static void drop_samples(const char *reason)
{
    fprintf(stderr, "prefill timing: dropping GPU samples for this request (%s)\n", reason);
    timer.sampling_failed = true;
    prefill_timing_sampling = 0;
    timer.report.sampled_layers = 0;
    for (int i = 0; i < PREFILL_CARDS; i++) {
        memset(timer.report.cards[i].gpu_ns, 0, sizeof timer.report.cards[i].gpu_ns);
        timer.cards[i].mark_count = 0;
        timer.cards[i].sampling = timer.cards[i].waves_sampled = false;
    }
}

static void record_mark(CardClock *clock, uint32_t work)
{
    if (clock->mark_count == MARK_CAPACITY) {
        drop_samples("too many marks");
        return;
    }
    void **event = &clock->marks[clock->mark_count];
    if (!*event && timer.platform.create_event(event) != 0) {
        *event = NULL;
        drop_samples("event creation failed");
        return;
    }
    if (timer.platform.record_event(*event, clock->stream) != 0) {
        drop_samples("event record failed");
        return;
    }
    clock->work[clock->mark_count++] = (uint8_t)work;
}

static void collect_marks(uint32_t device)
{
    CardClock *clock = &timer.cards[device];
    for (uint32_t i = 1; i < clock->mark_count; i++) {
        if (clock->work[i] >= PREFILL_WORK_COUNT)
            continue;
        float ms;
        if (timer.platform.elapsed_ms(&ms, clock->marks[i - 1], clock->marks[i]) != 0 || !(ms >= 0.0f)) {
            drop_samples("elapsed time unavailable");
            return;
        }
        timer.report.cards[device].gpu_ns[clock->work[i]] += (uint64_t)((double)ms * 1e6 + 0.5);
    }
    clock->mark_count = 0;
}

void prefill_timing_drained(uint32_t device)
{
    if (!prefill_timing_active)
        return;
    device = device_of(device);
    advance(timer.owner);
    collect_marks(device);
    settle_waves(device);
}

void prefill_timing_begin_grant(uint32_t device)
{
    if (!timer.enabled || timer.skipped)
        return;
    timer.disk_known = timer.disk_known && timer.platform.read_disk_bytes(&timer.disk_bytes);
    for (int i = 0; i < PREFILL_CARDS; i++) {
        /* Setup before the first input borrows and arranges cache memory. */
        timer.cards[i].phase = PREFILL_BOOKKEEPING;
        timer.cards[i].settled = timer.accounts[i];
        timer.cards[i].sampling = timer.cards[i].waves_sampled = false;
        timer.cards[i].visits = 0;
    }
    timer.owner = device_of(device);
    timer.marked_ns = timer.platform.now_ns();
    timer.rotation++;
    prefill_timing_active = 1;
}

static void finish_grant_disk(void)
{
    uint64_t end;
    if (!timer.disk_known || !timer.platform.read_disk_bytes(&end) || end < timer.disk_bytes) {
        timer.disk_known = false;
        timer.report.disk_read_bytes = timer.report.disk_measured = 0;
        return;
    }
    timer.report.disk_read_bytes += end - timer.disk_bytes;
    timer.report.disk_measured = 1;
}

void prefill_timing_end_grant(uint32_t tokens)
{
    if (!prefill_timing_active)
        return;
    for (uint32_t i = 0; i < PREFILL_CARDS; i++) {
        prefill_timing_drained(i);
        PrefillCardTiming *card = &timer.report.cards[i];
        card->expert_bytes = timer.accounts[i].bytes;
        card->expert_picks = timer.accounts[i].picks;
        card->cached_picks = timer.accounts[i].cached_picks;
    }
    finish_grant_disk();
    timer.report.tokens += tokens;
    prefill_timing_active = prefill_timing_sampling = 0;
}

static uint32_t known_group(uint32_t group)
{
    return group < PREFILL_GROUP_COUNT ? group : PREFILL_OTHER;
}

void prefill_timing_enter(uint32_t site)
{
    if (prefill_timing_active)
        set_phase(device_of(site), known_group(value_of(site)));
}

void prefill_timing_interrupt(uint32_t site)
{
    if (!prefill_timing_active)
        return;
    CardClock *clock = &timer.cards[device_of(site)];
    clock->interrupted = clock->phase;
    set_phase(device_of(site), known_group(value_of(site)));
}

void prefill_timing_resume(uint32_t device)
{
    if (prefill_timing_active)
        set_phase(device_of(device), timer.cards[device_of(device)].interrupted);
}

void prefill_timing_begin_layer(uint32_t site, void *stream)
{
    if (!prefill_timing_active)
        return;
    uint32_t device = device_of(site);
    CardClock *clock = &timer.cards[device];
    set_phase(device, PREFILL_GPU_MATH);
    timer.report.layers++;
    clock->stream = stream;
    clock->sampling = timer.sample_every && !timer.sampling_failed &&
                      (clock->visits++ + timer.rotation) % timer.sample_every == 0;
    timer.report.sampled_layers += clock->sampling;
    prefill_timing_sampling = timer.cards[0].sampling || timer.cards[1].sampling;
    if (clock->sampling)
        record_mark(clock, PREFILL_WORK_IDLE);
}

void prefill_timing_mark(uint32_t site)
{
    CardClock *clock = &timer.cards[device_of(site)];
    if (prefill_timing_active && clock->sampling)
        record_mark(clock, value_of(site));
}

void prefill_timing_routed(uint32_t device)
{
    if (!prefill_timing_active)
        return;
    set_phase(device_of(device), PREFILL_BOOKKEEPING);
}

void prefill_timing_begin_waves(uint32_t device)
{
    if (!prefill_timing_active)
        return;
    set_phase(device_of(device), WAVE_PHASE);
    /* These waves settle at the next fence, after the following layer began. */
    timer.cards[device_of(device)].waves_sampled = timer.cards[device_of(device)].sampling;
}

void prefill_timing_end_waves(uint32_t device)
{
    if (!prefill_timing_active)
        return;
    set_phase(device_of(device), PREFILL_GPU_MATH);
    prefill_timing_mark(PREFILL_SITE(device_of(device), PREFILL_WORK_IDLE));
}

const PrefillTimingReport *prefill_timing_finish(void)
{
    return &timer.report;
}
