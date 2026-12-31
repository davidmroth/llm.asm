#ifndef DECODE_TIMING_H
#define DECODE_TIMING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Mirrors decode_timing.inc and 07-inference-api/src/moe/decode_timing.rs. */
enum DecodeGroup {
    DECODE_INPUT,
    DECODE_LAUNCH,
    DECODE_GPU_WAIT,
    DECODE_EXPERTS,
    DECODE_READAHEAD,
    DECODE_SWITCH,
    DECODE_SELECT,
    DECODE_API,
    DECODE_OTHER,
    DECODE_GROUP_COUNT
};

enum DecodeGpuWork {
    DECODE_GPU_LINEAR_ATTENTION,
    DECODE_GPU_FULL_ATTENTION,
    DECODE_GPU_ROUTING,
    DECODE_GPU_EXPERTS,
    DECODE_GPU_SHARED_EXPERT,
    DECODE_GPU_WORK_COUNT
};

enum { DECODE_CARDS = 2, DECODE_DEFAULT_SAMPLE_EVERY = 32 };

typedef struct DecodeCardTiming {
    uint64_t group_ns[DECODE_GROUP_COUNT];
    uint64_t gpu_ns[DECODE_GPU_WORK_COUNT];
    uint64_t expert_capacity;
} DecodeCardTiming;

/* DEC1 payload. Every group_ns entry together sums to total_ns. */
typedef struct DecodeTimingReport {
    uint64_t tokens;
    uint64_t total_ns;
    uint64_t disk_read_bytes;
    uint64_t disk_measured;
    uint64_t sampled_tokens;
    uint64_t sample_every;
    DecodeCardTiming cards[DECODE_CARDS];
} DecodeTimingReport;

/* Clock, disk counter and GPU event sources. GPU calls return 0 on success. */
typedef struct DecodeTimingPlatform {
    uint64_t (*now_ns)(void);
    bool (*read_disk_bytes)(uint64_t *bytes);
    int (*create_event)(void **event);
    int (*record_event)(void *event, void *stream);
    int (*elapsed_ms)(float *ms, void *begin, void *end);
} DecodeTimingPlatform;

/* Nonzero while a reply is being timed. Assembly hooks test these first. */
extern uint8_t decode_timing_active;
extern uint8_t decode_timing_sampling;

/* The system clock, process disk counter and CUDA events. */
const DecodeTimingPlatform *decode_timing_system_platform(void);
/* Enables timing with the system clock and CUDA events. */
void decode_timing_enable(void);
/* Enables timing with explicit sources. sample_every 0 disables GPU samples. */
void decode_timing_configure(const DecodeTimingPlatform *platform, uint32_t sample_every);
uint32_t decode_timing_parse_interval(const char *text);
uint32_t decode_timing_parse_interval_or(const char *text, uint32_t fallback);
bool decode_timing_parse_disk_bytes(const char *io_text, uint64_t *bytes);

/* Clears the previous reply. A nonzero `skip` leaves this reply untimed. */
void decode_timing_reset(uint32_t skip);
void decode_timing_begin_token(uint32_t device);
/* Charges time since the last transition and starts `group`. */
void decode_timing_enter(uint32_t group);
/* Call after the router fence of the current device. */
void decode_timing_routed(uint32_t expert_capacity);
/* Call after the current device drained and before its context changes. */
void decode_timing_leave_device(void);
void decode_timing_arrive_device(uint32_t device);
/* Call after the final fence of a token. */
void decode_timing_end_token(void);

void decode_timing_gpu_begin(uint32_t work, void *stream);
/* Ends the open span on the stream it began on. */
void decode_timing_gpu_end(void);

/* Stops timing and returns the report, valid until the next reset. */
const DecodeTimingReport *decode_timing_finish(void);

#endif
