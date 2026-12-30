#ifndef SHARED_CUDA_STAGE_COPY_H
#define SHARED_CUDA_STAGE_COPY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Copy an expert weight bundle from host mmap RAM into a pinned DMA staging
 * buffer using multi-core AVX2 non-temporal stores when profitable.
 * Falls back cleanly to single-thread copy for small or unaligned transfers.
 */
void stage_copy_parallel(void *dst, const void *src, size_t bytes);

/*
 * Return and clear the major faults that helper threads took on behalf of
 * the calling thread, which per-thread rusage on the caller cannot see.
 */
uint64_t stage_copy_take_helper_faults(void);

/* Override thread count per copy pool (1..8). Primarily for tests/tuning. */
void stage_copy_set_threads(uint32_t threads);
uint32_t stage_copy_get_threads(void);

/* Join and release background worker threads cleanly. */
void stage_copy_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
