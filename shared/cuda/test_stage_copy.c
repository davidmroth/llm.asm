#define _GNU_SOURCE
#include "stage_copy.h"

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    GUARD_BYTES = 128,
    GUARD_FILL = 0xA5,
    EXPERT_BUNDLE_BYTES = 2764800, /* Exact Flash Next Q4_0 bundle size */
};

static void fill_pattern(uint8_t *buf, size_t len, uint32_t seed) {
    for (size_t i = 0; i < len; ++i) {
        buf[i] = (uint8_t)((i * 131u + seed * 17u) ^ (i >> 7));
    }
}

static void check_copy(size_t len, size_t dst_misalign, uint32_t threads, uint32_t seed) {
    stage_copy_set_threads(threads);
    size_t alloc = len + 2 * GUARD_BYTES + 64;
    uint8_t *src = aligned_alloc(64, (alloc + 63u) & ~(size_t)63u);
    uint8_t *dst_raw = aligned_alloc(64, (alloc + 63u) & ~(size_t)63u);
    assert(src && dst_raw);

    fill_pattern(src, len, seed);
    memset(dst_raw, GUARD_FILL, alloc);
    uint8_t *dst = dst_raw + GUARD_BYTES + dst_misalign;

    stage_copy_parallel(dst, src, len);

    for (size_t i = 0; i < GUARD_BYTES + dst_misalign; ++i) {
        assert(dst_raw[i] == GUARD_FILL);
    }
    if (len > 0) {
        assert(memcmp(dst, src, len) == 0);
    }
    for (size_t i = 0; i < GUARD_BYTES; ++i) {
        assert(dst[len + i] == GUARD_FILL);
    }

    free(src);
    free(dst_raw);
}

static void test_it_copies_exact_bytes_across_sizes_alignments_and_threads(void) {
    const size_t sizes[] = {0, 1, 127, 128, 4095, 65536, 262144, 262145, EXPERT_BUNDLE_BYTES};
    const uint32_t threads[] = {1, 2, 4, 8};
    for (size_t ti = 0; ti < sizeof(threads) / sizeof(threads[0]); ++ti) {
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
            check_copy(sizes[si], 0, threads[ti], (uint32_t)(ti * 31 + si + 1));
            check_copy(sizes[si], 7, threads[ti], (uint32_t)(ti * 37 + si + 3));
        }
    }
}

typedef struct ConcurrentArg {
    uint32_t id;
} ConcurrentArg;

static void *concurrent_copier(void *raw) {
    ConcurrentArg *arg = (ConcurrentArg *)raw;
    size_t len = EXPERT_BUNDLE_BYTES;
    size_t alloc = (len + 63u) & ~(size_t)63u;
    uint8_t *src = aligned_alloc(64, alloc);
    uint8_t *dst = aligned_alloc(64, alloc);
    assert(src && dst);

    for (uint32_t iter = 0; iter < 16; ++iter) {
        fill_pattern(src, len, arg->id * 100u + iter);
        memset(dst, 0, len);
        stage_copy_parallel(dst, src, len);
        assert(memcmp(dst, src, len) == 0);
    }

    free(src);
    free(dst);
    return NULL;
}

static void test_it_handles_concurrent_dual_gpu_callers(void) {
    stage_copy_set_threads(4);
    pthread_t th[3];
    ConcurrentArg args[3] = {{1}, {2}, {3}};
    for (int i = 0; i < 3; ++i) {
        assert(pthread_create(&th[i], NULL, concurrent_copier, &args[i]) == 0);
    }
    for (int i = 0; i < 3; ++i) {
        assert(pthread_join(th[i], NULL) == 0);
    }
}

static void test_it_wakes_cleanly_after_helpers_park(void) {
    stage_copy_set_threads(4);
    check_copy(EXPERT_BUNDLE_BYTES, 0, 4, 11);
    usleep(20000); /* 20 ms: helpers finish spin and park on condvar */
    check_copy(EXPERT_BUNDLE_BYTES, 0, 4, 22);
    stage_copy_shutdown();
    /* Verify re-initialization after shutdown works cleanly. */
    check_copy(EXPERT_BUNDLE_BYTES, 0, 4, 33);
}

static void test_it_reports_no_helper_faults_for_resident_memory(void) {
    stage_copy_set_threads(4);
    check_copy(EXPERT_BUNDLE_BYTES, 0, 4, 7);
    (void)stage_copy_take_helper_faults();
    check_copy(EXPERT_BUNDLE_BYTES, 0, 4, 8);
    assert(stage_copy_take_helper_faults() == 0);
}

int main(void) {
    test_it_reports_no_helper_faults_for_resident_memory();
    test_it_copies_exact_bytes_across_sizes_alignments_and_threads();
    test_it_handles_concurrent_dual_gpu_callers();
    test_it_wakes_cleanly_after_helpers_park();
    stage_copy_shutdown();
    puts("test_stage_copy: OK");
    return 0;
}
