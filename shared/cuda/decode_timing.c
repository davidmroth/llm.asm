#define _POSIX_C_SOURCE 200809L
#include "decode_timing.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

_Static_assert(sizeof(DecodeTimingReport) == 288, "DEC1 payload size");

enum { SPAN_CAPACITY = 256, MAX_SAMPLE_EVERY = 1 << 20 };

typedef struct GpuSpan {
    void *begin;
    void *end;
    void *stream;
    uint32_t work;
} GpuSpan;

typedef struct SpanPool {
    GpuSpan spans[SPAN_CAPACITY];
    uint32_t pending;
    bool open;
} SpanPool;

typedef struct DecodeTimer {
    DecodeTimingPlatform platform;
    DecodeTimingReport report;
    SpanPool pools[DECODE_CARDS];
    uint64_t started_ns;
    uint64_t marked_ns;
    uint64_t disk_start;
    uint32_t sample_every;
    uint32_t device;
    uint32_t group;
    bool enabled;
    bool skipped;
    bool disk_known;
    bool sampling_failed;
} DecodeTimer;

uint8_t decode_timing_active;
uint8_t decode_timing_sampling;
static DecodeTimer timer;

int cuEventCreate(void **event, unsigned flags);
int cuEventRecord(void *event, void *stream);
int cuEventElapsedTime(float *ms, void *begin, void *end);

static uint64_t read_monotonic_ns(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000u + (uint64_t)now.tv_nsec;
}

bool decode_timing_parse_disk_bytes(const char *io_text, uint64_t *bytes)
{
    static const char key[] = "read_bytes:";
    for (const char *line = io_text; line; ) {
        if (strncmp(line, key, sizeof key - 1) == 0) {
            const char *digits = line + sizeof key - 1;
            char *end;
            errno = 0;
            unsigned long long value = strtoull(digits, &end, 10);
            if (end == digits || errno || (*end != '\n' && *end != '\0'))
                return false;
            *bytes = value;
            return true;
        }
        line = strchr(line, '\n');
        if (line)
            line++;
    }
    return false;
}

static bool read_process_disk_bytes(uint64_t *bytes)
{
    char text[512];
    int fd = open("/proc/self/io", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return false;
    ssize_t length = read(fd, text, sizeof text - 1);
    close(fd);
    if (length <= 0)
        return false;
    text[length] = '\0';
    return decode_timing_parse_disk_bytes(text, bytes);
}

static int create_cuda_event(void **event)
{
    return cuEventCreate(event, 0);
}

static const DecodeTimingPlatform system_platform = {
    .now_ns = read_monotonic_ns,
    .read_disk_bytes = read_process_disk_bytes,
    .create_event = create_cuda_event,
    .record_event = cuEventRecord,
    .elapsed_ms = cuEventElapsedTime,
};

const DecodeTimingPlatform *decode_timing_system_platform(void)
{
    return &system_platform;
}

uint32_t decode_timing_parse_interval_or(const char *text, uint32_t fallback)
{
    if (!text || *text < '0' || *text > '9')
        return fallback;
    char *end;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno || *end || value > MAX_SAMPLE_EVERY)
        return fallback;
    return (uint32_t)value;
}

uint32_t decode_timing_parse_interval(const char *text)
{
    return decode_timing_parse_interval_or(text, DECODE_DEFAULT_SAMPLE_EVERY);
}

void decode_timing_enable(void)
{
    decode_timing_configure(&system_platform,
                            decode_timing_parse_interval(getenv("ASM_DECODE_SAMPLE_EVERY")));
}

void decode_timing_configure(const DecodeTimingPlatform *platform, uint32_t sample_every)
{
    memset(&timer, 0, sizeof timer);
    timer.platform = *platform;
    timer.sample_every = sample_every;
    timer.enabled = true;
    decode_timing_reset(0);
}

static void clear_spans(void)
{
    for (int card = 0; card < DECODE_CARDS; card++) {
        timer.pools[card].pending = 0;
        timer.pools[card].open = false;
    }
}

void decode_timing_reset(uint32_t skip)
{
    timer.skipped = skip != 0;
    memset(&timer.report, 0, sizeof timer.report);
    timer.report.sample_every = timer.sample_every;
    timer.sampling_failed = false;
    timer.disk_known = false;
    decode_timing_active = 0;
    decode_timing_sampling = 0;
    clear_spans();
}

static DecodeCardTiming *current_card(void)
{
    return &timer.report.cards[timer.device];
}

static void charge_elapsed(void)
{
    uint64_t now = timer.platform.now_ns();
    if (now < timer.marked_ns)
        return;
    current_card()->group_ns[timer.group] += now - timer.marked_ns;
    timer.marked_ns = now;
}

void decode_timing_enter(uint32_t group)
{
    if (!decode_timing_active)
        return;
    charge_elapsed();
    timer.group = group < DECODE_GROUP_COUNT ? group : DECODE_OTHER;
}

static void drop_gpu_samples(const char *reason)
{
    fprintf(stderr, "decode timing: dropping GPU samples for this reply (%s)\n", reason);
    timer.sampling_failed = true;
    decode_timing_sampling = 0;
    timer.report.sampled_tokens = 0;
    for (int card = 0; card < DECODE_CARDS; card++)
        memset(timer.report.cards[card].gpu_ns, 0, sizeof timer.report.cards[card].gpu_ns);
    clear_spans();
}

static bool record_event(void **event, void *stream)
{
    if (!*event && timer.platform.create_event(event) != 0) {
        *event = NULL;
        return false;
    }
    return timer.platform.record_event(*event, stream) == 0;
}

void decode_timing_gpu_begin(uint32_t work, void *stream)
{
    if (!decode_timing_sampling)
        return;
    SpanPool *pool = &timer.pools[timer.device];
    if (work >= DECODE_GPU_WORK_COUNT || pool->open || pool->pending == SPAN_CAPACITY) {
        drop_gpu_samples("unexpected span");
        return;
    }
    GpuSpan *span = &pool->spans[pool->pending];
    if (!record_event(&span->begin, stream)) {
        drop_gpu_samples("event record failed");
        return;
    }
    span->work = work;
    span->stream = stream;
    pool->open = true;
}

void decode_timing_gpu_end(void)
{
    if (!decode_timing_sampling)
        return;
    SpanPool *pool = &timer.pools[timer.device];
    if (!pool->open) {
        drop_gpu_samples("span end without start");
        return;
    }
    GpuSpan *span = &pool->spans[pool->pending];
    if (!record_event(&span->end, span->stream)) {
        drop_gpu_samples("event record failed");
        return;
    }
    pool->open = false;
    pool->pending++;
}

/* Only valid behind an existing fence: this never waits for the GPU. */
static void collect_spans(void)
{
    if (!decode_timing_sampling)
        return;
    SpanPool *pool = &timer.pools[timer.device];
    if (pool->open) {
        drop_gpu_samples("span crossed a fence");
        return;
    }
    for (uint32_t i = 0; i < pool->pending; i++) {
        GpuSpan *span = &pool->spans[i];
        float ms;
        if (timer.platform.elapsed_ms(&ms, span->begin, span->end) != 0 || !(ms >= 0.0f)) {
            drop_gpu_samples("elapsed time unavailable");
            return;
        }
        current_card()->gpu_ns[span->work] += (uint64_t)((double)ms * 1e6 + 0.5);
    }
    pool->pending = 0;
}

static void start_reply(void)
{
    timer.disk_known = timer.platform.read_disk_bytes(&timer.disk_start);
    timer.started_ns = timer.marked_ns = timer.platform.now_ns();
    decode_timing_active = 1;
}

static bool is_sampled(uint64_t index)
{
    return timer.sample_every && !timer.sampling_failed && index % timer.sample_every == 0;
}

void decode_timing_begin_token(uint32_t device)
{
    if (!timer.enabled || timer.skipped || device >= DECODE_CARDS)
        return;
    if (decode_timing_active)
        charge_elapsed();
    else
        start_reply();
    timer.device = device;
    timer.group = DECODE_INPUT;
    decode_timing_sampling = is_sampled(timer.report.tokens);
    timer.report.sampled_tokens += decode_timing_sampling;
    timer.report.tokens++;
}

void decode_timing_routed(uint32_t expert_capacity)
{
    if (!decode_timing_active)
        return;
    decode_timing_enter(DECODE_EXPERTS);
    current_card()->expert_capacity = expert_capacity;
    collect_spans();
}

void decode_timing_leave_device(void)
{
    if (!decode_timing_active)
        return;
    decode_timing_enter(DECODE_SWITCH);
    collect_spans();
}

void decode_timing_arrive_device(uint32_t device)
{
    if (!decode_timing_active || device >= DECODE_CARDS)
        return;
    charge_elapsed();
    timer.device = device;
    timer.group = DECODE_LAUNCH;
}

void decode_timing_end_token(void)
{
    if (!decode_timing_active)
        return;
    decode_timing_enter(DECODE_OTHER);
    collect_spans();
    decode_timing_sampling = 0;
}

static void finish_disk_count(void)
{
    uint64_t disk_end;
    if (!timer.disk_known || !timer.platform.read_disk_bytes(&disk_end) ||
        disk_end < timer.disk_start)
        return;
    timer.report.disk_read_bytes = disk_end - timer.disk_start;
    timer.report.disk_measured = 1;
}

const DecodeTimingReport *decode_timing_finish(void)
{
    if (decode_timing_active) {
        charge_elapsed();
        timer.report.total_ns = timer.marked_ns - timer.started_ns;
        decode_timing_active = 0;
        decode_timing_sampling = 0;
        finish_disk_count();
    }
    return &timer.report;
}
