#include "decode_timing.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint64_t clock_ns;
static uint64_t disk_bytes;
static bool disk_available;
static int events_created;
static int events_recorded;
static int fail_record_at;
static bool fail_elapsed;
static float span_ms;
static void *last_stream;
static int stream;

/* The module's default platform references CUDA; tests inject their own. */
int cuEventCreate(void **event, unsigned flags) { (void)event; (void)flags; return 1; }
int cuEventRecord(void *event, void *stream) { (void)event; (void)stream; return 1; }
int cuEventElapsedTime(float *ms, void *a, void *b) { (void)ms; (void)a; (void)b; return 1; }

static uint64_t fake_now(void) { return clock_ns; }
static bool fake_disk(uint64_t *bytes) { *bytes = disk_bytes; return disk_available; }
static int fake_create(void **event) { *event = (void *)(uintptr_t)++events_created; return 0; }
static int fake_record(void *event, void *stream)
{
    assert(event);
    last_stream = stream;
    return ++events_recorded == fail_record_at;
}
static int fake_elapsed(float *ms, void *begin, void *end)
{
    assert(begin && end && begin != end);
    *ms = span_ms;
    return fail_elapsed;
}

static const DecodeTimingPlatform platform = {
    fake_now, fake_disk, fake_create, fake_record, fake_elapsed,
};

static void setup(uint32_t sample_every)
{
    clock_ns = 1000;
    disk_bytes = 4096;
    disk_available = true;
    events_created = events_recorded = fail_record_at = 0;
    fail_elapsed = false;
    span_ms = 0.5f;
    decode_timing_configure(&platform, sample_every);
}

static void spend(uint32_t group, uint64_t ns)
{
    decode_timing_enter(group);
    clock_ns += ns;
}

static void record_span(uint32_t work)
{
    decode_timing_gpu_begin(work, &stream);
    decode_timing_gpu_end();
}

static uint64_t sum_groups(const DecodeTimingReport *report)
{
    uint64_t sum = 0;
    for (int card = 0; card < DECODE_CARDS; card++)
        for (int group = 0; group < DECODE_GROUP_COUNT; group++)
            sum += report->cards[card].group_ns[group];
    return sum;
}

static void test_groups_add_up_to_total(void)
{
    setup(0);
    decode_timing_begin_token(0);
    clock_ns += 10;
    for (uint32_t group = 1; group < DECODE_GROUP_COUNT; group++)
        spend(group, 10 + group);
    const DecodeTimingReport *report = decode_timing_finish();
    assert(report->tokens == 1);
    assert(report->cards[0].group_ns[DECODE_INPUT] == 10);
    assert(report->cards[0].group_ns[DECODE_API] == 17);
    assert(report->total_ns == 126);
    assert(sum_groups(report) == report->total_ns);
}

static void test_time_follows_the_active_device(void)
{
    setup(0);
    decode_timing_begin_token(0);
    decode_timing_leave_device();
    clock_ns += 5;
    decode_timing_arrive_device(1);
    clock_ns += 7;
    decode_timing_routed(3000);
    clock_ns += 11;
    decode_timing_leave_device();
    decode_timing_arrive_device(0);
    decode_timing_routed(2000);
    decode_timing_end_token();
    clock_ns += 3;
    const DecodeTimingReport *report = decode_timing_finish();
    assert(report->cards[0].group_ns[DECODE_SWITCH] == 5);
    assert(report->cards[1].group_ns[DECODE_LAUNCH] == 7);
    assert(report->cards[1].group_ns[DECODE_EXPERTS] == 11);
    assert(report->cards[0].group_ns[DECODE_OTHER] == 3);
    assert(report->cards[0].expert_capacity == 2000);
    assert(report->cards[1].expert_capacity == 3000);
}

static void test_gap_between_tokens_is_counted(void)
{
    setup(0);
    decode_timing_begin_token(0);
    spend(DECODE_API, 40);
    decode_timing_begin_token(0);
    const DecodeTimingReport *report = decode_timing_finish();
    assert(report->tokens == 2);
    assert(report->cards[0].group_ns[DECODE_API] == 40);
}

static void test_unknown_group_counts_as_other(void)
{
    setup(0);
    decode_timing_begin_token(0);
    spend(99, 8);
    assert(decode_timing_finish()->cards[0].group_ns[DECODE_OTHER] == 8);
}

static void test_backwards_clock_keeps_groups_consistent(void)
{
    setup(0);
    decode_timing_begin_token(0);
    spend(DECODE_LAUNCH, 20);
    decode_timing_enter(DECODE_API);
    clock_ns -= 15;
    spend(DECODE_OTHER, 25);
    const DecodeTimingReport *report = decode_timing_finish();
    assert(report->total_ns == 30);
    assert(sum_groups(report) == 30);
}

static void test_disk_reads_cover_only_the_reply(void)
{
    setup(0);
    disk_bytes += 100;
    decode_timing_begin_token(0);
    disk_bytes += 8192;
    const DecodeTimingReport *report = decode_timing_finish();
    assert(report->disk_measured == 1);
    assert(report->disk_read_bytes == 8192);
}

static void test_missing_disk_counter_is_reported_unknown(void)
{
    setup(0);
    disk_available = false;
    decode_timing_begin_token(0);
    const DecodeTimingReport *report = decode_timing_finish();
    assert(report->disk_measured == 0 && report->disk_read_bytes == 0);
}

static void test_reset_clears_the_previous_reply(void)
{
    setup(0);
    decode_timing_begin_token(0);
    spend(DECODE_LAUNCH, 50);
    decode_timing_finish();
    decode_timing_reset(0);
    spend(DECODE_LAUNCH, 50);
    const DecodeTimingReport *report = decode_timing_finish();
    assert(report->tokens == 0 && report->total_ns == 0 && sum_groups(report) == 0);
}

static void test_skipped_reply_is_untimed(void)
{
    setup(1);
    decode_timing_reset(1);
    decode_timing_begin_token(0);
    assert(!decode_timing_active && !decode_timing_sampling);
    assert(decode_timing_finish()->tokens == 0);
    decode_timing_reset(0);
    decode_timing_begin_token(0);
    assert(decode_timing_active);
}

static void test_gpu_work_is_sampled_at_the_interval(void)
{
    setup(4);
    for (int token = 0; token < 9; token++) {
        decode_timing_begin_token(0);
        record_span(DECODE_GPU_FULL_ATTENTION);
        decode_timing_routed(100);
        decode_timing_arrive_device(1);
        record_span(DECODE_GPU_EXPERTS);
        decode_timing_leave_device();
        decode_timing_arrive_device(0);
        decode_timing_end_token();
    }
    const DecodeTimingReport *report = decode_timing_finish();
    assert(report->sampled_tokens == 3 && report->sample_every == 4);
    assert(report->cards[0].gpu_ns[DECODE_GPU_FULL_ATTENTION] == 1500000);
    assert(report->cards[1].gpu_ns[DECODE_GPU_EXPERTS] == 1500000);
    assert(last_stream == &stream);
    assert(events_created == 4);
}

static void test_zero_interval_records_no_events(void)
{
    setup(0);
    decode_timing_begin_token(0);
    record_span(DECODE_GPU_ROUTING);
    decode_timing_end_token();
    assert(events_recorded == 0);
    assert(decode_timing_finish()->sampled_tokens == 0);
}

static void assert_samples_dropped_but_timing_kept(void)
{
    decode_timing_end_token();
    spend(DECODE_API, 9);
    decode_timing_begin_token(0);
    assert(!decode_timing_sampling);
    const DecodeTimingReport *report = decode_timing_finish();
    assert(report->sampled_tokens == 0);
    assert(report->cards[0].gpu_ns[DECODE_GPU_ROUTING] == 0);
    assert(report->tokens == 2 && report->total_ns == 9);
}

static void test_failed_event_drops_only_gpu_samples(void)
{
    setup(1);
    fail_record_at = 4;
    decode_timing_begin_token(0);
    record_span(DECODE_GPU_ROUTING);
    decode_timing_routed(1);
    record_span(DECODE_GPU_EXPERTS);
    assert_samples_dropped_but_timing_kept();
}

static void test_failed_elapsed_time_drops_only_gpu_samples(void)
{
    setup(1);
    fail_elapsed = true;
    decode_timing_begin_token(0);
    record_span(DECODE_GPU_ROUTING);
    assert_samples_dropped_but_timing_kept();
}

static void test_unbalanced_span_drops_only_gpu_samples(void)
{
    setup(1);
    decode_timing_begin_token(0);
    decode_timing_gpu_begin(DECODE_GPU_ROUTING, &stream);
    assert_samples_dropped_but_timing_kept();
}

static void test_sampling_recovers_on_the_next_reply(void)
{
    setup(1);
    decode_timing_begin_token(0);
    decode_timing_gpu_end();
    decode_timing_finish();
    decode_timing_reset(0);
    decode_timing_begin_token(0);
    assert(decode_timing_sampling);
}

static void test_interval_parsing(void)
{
    assert(decode_timing_parse_interval(NULL) == 32);
    assert(decode_timing_parse_interval("64") == 64);
    assert(decode_timing_parse_interval("0") == 0);
    assert(decode_timing_parse_interval("-1") == 32);
    assert(decode_timing_parse_interval("8x") == 32);
    assert(decode_timing_parse_interval("99999999999") == 32);
}

static void test_disk_counter_parsing(void)
{
    uint64_t bytes = 0;
    assert(decode_timing_parse_disk_bytes(
        "rchar: 5\nread_bytes: 4096\nwrite_bytes: 1\ncancelled_write_bytes: 0\n", &bytes));
    assert(bytes == 4096);
    assert(!decode_timing_parse_disk_bytes("cancelled_read_bytes: 7\n", &bytes));
    assert(!decode_timing_parse_disk_bytes("read_bytes: none\n", &bytes));
}

int main(void)
{
    test_groups_add_up_to_total();
    test_time_follows_the_active_device();
    test_gap_between_tokens_is_counted();
    test_unknown_group_counts_as_other();
    test_backwards_clock_keeps_groups_consistent();
    test_disk_reads_cover_only_the_reply();
    test_missing_disk_counter_is_reported_unknown();
    test_reset_clears_the_previous_reply();
    test_skipped_reply_is_untimed();
    test_gpu_work_is_sampled_at_the_interval();
    test_zero_interval_records_no_events();
    test_failed_event_drops_only_gpu_samples();
    test_failed_elapsed_time_drops_only_gpu_samples();
    test_unbalanced_span_drops_only_gpu_samples();
    test_sampling_recovers_on_the_next_reply();
    test_interval_parsing();
    test_disk_counter_parsing();
    puts("decode timing tests passed");
    return 0;
}
