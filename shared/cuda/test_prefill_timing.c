#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prefill_timing.h"

#define CHECK(condition)                                                                               \
    do {                                                                                               \
        if (!(condition)) {                                                                            \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);                            \
            exit(1);                                                                                   \
        }                                                                                              \
    } while (0)

enum { MS = 1000000 };

int cuEventCreate(void **event, unsigned flags) { (void)event; (void)flags; return 1; }
int cuEventRecord(void *event, void *stream) { (void)event; (void)stream; return 1; }
int cuEventElapsedTime(float *ms, void *a, void *b) { (void)ms; (void)a; (void)b; return 1; }

static uint64_t now, disk, events[256];
static int event_count;
static bool disk_ok, events_ok;
static PrefillExpertAccount accounts[PREFILL_CARDS];
static const PrefillTimingReport *report;

static uint64_t fake_now(void) { return now; }
static bool fake_disk(uint64_t *bytes) { *bytes = disk; return disk_ok; }
static int fake_create(void **event) { *event = &events[event_count++]; return 0; }
static int fake_record(void *event, void *stream) { (void)stream; *(uint64_t *)event = now; return 0; }
static int fake_elapsed(float *ms, void *a, void *b)
{
    *ms = (float)((double)(*(uint64_t *)b - *(uint64_t *)a) / MS);
    return events_ok ? 0 : 1;
}

static void start(uint32_t every)
{
    DecodeTimingPlatform platform = {fake_now, fake_disk, fake_create, fake_record, fake_elapsed};
    now = 1000;
    disk = 100;
    event_count = 0;
    disk_ok = events_ok = true;
    memset(accounts, 0, sizeof accounts);
    prefill_timing_configure(&platform, accounts, every);
    report = prefill_timing_finish();
}

static void pass(uint64_t ms) { now += ms * MS; }
static uint64_t group(int card, enum PrefillGroup g) { return report->cards[card].group_ns[g] / MS; }
static uint64_t work(int card, enum PrefillGpuWork w) { return report->cards[card].gpu_ns[w] / MS; }
static void mark(int card, enum PrefillGpuWork w) { prefill_timing_mark(PREFILL_SITE(card, w)); }

static void route(uint32_t card)
{
    prefill_timing_drained(card);
    prefill_timing_routed(card);
}

static void run_waves(uint32_t card, uint64_t wall_ms, uint64_t gpu_ms)
{
    route(card);
    prefill_timing_begin_waves(card);
    pass(wall_ms);
    prefill_timing_end_waves(card);
    accounts[card].math_ns += gpu_ms * MS;
}

static void test_groups_split_the_grant(void)
{
    start(0);
    prefill_timing_begin_grant(0);
    pass(1);
    prefill_timing_enter(PREFILL_SITE(0, PREFILL_INPUT));
    pass(2);
    prefill_timing_begin_layer(0, NULL);
    pass(3);
    prefill_timing_begin_layer(1, NULL);
    pass(4);
    prefill_timing_enter(PREFILL_SITE(1, 99));
    pass(5);
    prefill_timing_end_grant(700);
    CHECK(group(0, PREFILL_BOOKKEEPING) == 1 && group(0, PREFILL_INPUT) == 2);
    CHECK(group(0, PREFILL_GPU_MATH) == 3 && group(1, PREFILL_GPU_MATH) == 4 && group(1, PREFILL_OTHER) == 5);
    CHECK(report->total_ns == 15 * (uint64_t)MS && report->tokens == 700 && report->layers == 2);
    CHECK(!prefill_timing_active);
}

static void test_interrupt_restores_the_phase(void)
{
    start(0);
    prefill_timing_begin_grant(0);
    prefill_timing_begin_layer(0, NULL);
    prefill_timing_interrupt(PREFILL_SITE(0, PREFILL_BOOKKEEPING));
    pass(2);
    prefill_timing_resume(0);
    pass(3);
    prefill_timing_end_grant(1);
    CHECK(group(0, PREFILL_BOOKKEEPING) == 2 && group(0, PREFILL_GPU_MATH) == 3);
}

static void test_waves_split_into_math_disk_and_moving(void)
{
    start(0);
    accounts[0].math_ns = 50 * (uint64_t)MS;
    prefill_timing_begin_grant(0);
    prefill_timing_begin_layer(0, NULL);
    route(0);
    prefill_timing_begin_waves(0);
    accounts[0].drive_ns = 2 * MS;
    accounts[0].uploads = 1;
    accounts[0].bytes = 4096;
    accounts[0].picks = 10;
    accounts[0].cached_picks = 6;
    pass(10);
    prefill_timing_end_waves(0);
    accounts[0].math_ns += 5 * MS;
    prefill_timing_end_grant(1);
    CHECK(group(0, PREFILL_GPU_MATH) == 5 && group(0, PREFILL_DISK) == 2);
    CHECK(group(0, PREFILL_MOVE_EXPERTS) == 3);
    CHECK(report->cards[0].expert_bytes == 4096 && report->cards[0].expert_picks == 10);
    CHECK(report->cards[0].cached_picks == 6);
}

static void test_cached_waves_charge_the_rest_to_bookkeeping(void)
{
    start(0);
    prefill_timing_begin_grant(0);
    run_waves(0, 4, 3);
    route(0);
    run_waves(0, 2, 9);
    prefill_timing_end_grant(1);
    CHECK(group(0, PREFILL_GPU_MATH) == 5 && group(0, PREFILL_BOOKKEEPING) == 1);
    CHECK(report->total_ns == 6 * (uint64_t)MS);
}

static void test_marks_charge_gpu_work(void)
{
    start(1);
    prefill_timing_begin_grant(0);
    prefill_timing_begin_layer(1, NULL);
    CHECK(prefill_timing_sampling);
    pass(2);
    mark(1, PREFILL_WORK_MIXING);
    pass(3);
    mark(1, PREFILL_WORK_ROUTING);
    run_waves(1, 10, 4);
    pass(1);
    mark(1, PREFILL_WORK_SHARED_EXPERT);
    prefill_timing_end_grant(1);
    CHECK(work(1, PREFILL_WORK_MIXING) == 2 && work(1, PREFILL_WORK_ROUTING) == 3);
    CHECK(work(1, PREFILL_WORK_EXPERTS) == 4 && work(1, PREFILL_WORK_SHARED_EXPERT) == 1);
    CHECK(report->sampled_layers == 1 && !prefill_timing_sampling);
}

static void test_late_expert_math_keeps_its_layers_sampling(void)
{
    start(2);
    prefill_timing_begin_grant(0);
    for (int i = 0; i < 4; i++) {
        prefill_timing_begin_layer(0, NULL);
        run_waves(0, 5, prefill_timing_sampling ? 3 : 1);
    }
    prefill_timing_end_grant(1);
    CHECK(report->sampled_layers == 2 && work(0, PREFILL_WORK_EXPERTS) == 6);
}

static void test_sampling_rotates_between_grants(void)
{
    start(2);
    bool first[2];
    for (int i = 0; i < 2; i++) {
        prefill_timing_begin_grant(0);
        prefill_timing_begin_layer(0, NULL);
        first[i] = prefill_timing_sampling;
        prefill_timing_end_grant(1);
    }
    CHECK(first[0] != first[1] && report->tokens == 2);
}

static void test_event_failure_drops_samples_only(void)
{
    start(1);
    events_ok = false;
    prefill_timing_begin_grant(0);
    prefill_timing_begin_layer(0, NULL);
    pass(2);
    mark(0, PREFILL_WORK_MIXING);
    route(0);
    prefill_timing_begin_layer(0, NULL);
    CHECK(!prefill_timing_sampling);
    prefill_timing_end_grant(1);
    CHECK(report->sampled_layers == 0 && report->total_ns == 2 * (uint64_t)MS);
}

static void test_too_many_marks_drop_samples(void)
{
    start(1);
    prefill_timing_begin_grant(0);
    prefill_timing_begin_layer(0, NULL);
    for (int i = 0; i < 100; i++)
        mark(0, PREFILL_WORK_MIXING);
    prefill_timing_end_grant(1);
    CHECK(report->sampled_layers == 0 && report->layers == 1);
}

static void test_disk_bytes_accumulate_or_stay_unknown(void)
{
    start(0);
    prefill_timing_begin_grant(0);
    disk += 50;
    prefill_timing_end_grant(1);
    CHECK(report->disk_read_bytes == 50 && report->disk_measured == 1);
    disk_ok = false;
    prefill_timing_begin_grant(0);
    prefill_timing_end_grant(1);
    CHECK(report->disk_read_bytes == 0 && report->disk_measured == 0);
}

static void test_skipped_request_records_nothing(void)
{
    start(1);
    prefill_timing_reset(1);
    prefill_timing_begin_grant(0);
    prefill_timing_begin_layer(0, NULL);
    prefill_timing_enter(0);
    prefill_timing_interrupt(0);
    prefill_timing_resume(0);
    run_waves(0, 3, 1);
    prefill_timing_end_grant(5);
    CHECK(report->tokens == 0 && report->total_ns == 0 && report->layers == 0);
    prefill_timing_reset(0);
    prefill_timing_begin_grant(0);
    prefill_timing_end_grant(5);
    CHECK(report->tokens == 5 && report->sample_every == 1);
}

static void test_interval_falls_back_to_default(void)
{
    CHECK(prefill_timing_parse_interval("32") == 32 && prefill_timing_parse_interval("0") == 0);
    CHECK(prefill_timing_parse_interval(NULL) == PREFILL_DEFAULT_SAMPLE_EVERY);
    CHECK(prefill_timing_parse_interval("x") == PREFILL_DEFAULT_SAMPLE_EVERY);
}

int main(void)
{
    test_groups_split_the_grant();
    test_interrupt_restores_the_phase();
    test_waves_split_into_math_disk_and_moving();
    test_cached_waves_charge_the_rest_to_bookkeeping();
    test_marks_charge_gpu_work();
    test_late_expert_math_keeps_its_layers_sampling();
    test_sampling_rotates_between_grants();
    test_event_failure_drops_samples_only();
    test_too_many_marks_drop_samples();
    test_disk_bytes_accumulate_or_stay_unknown();
    test_skipped_request_records_nothing();
    test_interval_falls_back_to_default();
    puts("prefill timing tests passed");
    return 0;
}
