#ifndef SHARED_CUDA_PLE_PARALLEL_H
#define SHARED_CUDA_PLE_PARALLEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PleTiming {
    uint64_t calls;
    uint64_t tokens;
    uint64_t wall_ns;
    uint64_t major_faults;
    uint32_t threads;
} PleTiming;

/*
 * Stage `count` Per-Layer Embedding (PLE) rows into `dst` (stride = `hidden`
 * floats) in parallel while advancing g_prev_tok1 / g_prev_tok2 identically
 * to sequential host_lookup_ple_into calls.
 */
void ple_stage_batch(const uint32_t *tok_ids, uint32_t count, float *dst, uint32_t hidden);

/* Exact FP16 -> FP32 conversion matching ple.asm fp16_to_f32_scalar. */
float ple_fp16_to_f32(uint16_t bits);

/* Timing & fault accounting for PLE staging. */
void ple_timing_reset(void);
void ple_timing_snapshot(PleTiming *out);
void ple_timing_report_stderr(void);

/* Test / tuning hooks. */
void ple_stage_set_threads(uint32_t threads);
void ple_stage_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
