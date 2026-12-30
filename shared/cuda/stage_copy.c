#define _GNU_SOURCE
#include "stage_copy.h"

#include <cpuid.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

enum {
    STAGE_NUM_POOLS = 2,
    STAGE_DEFAULT_THREADS = 4,
    STAGE_MAX_THREADS = 8,
    STAGE_NT_MIN_BYTES = 65536,
    STAGE_PARALLEL_MIN_BYTES = 262144,
    STAGE_SPIN_ITERS = 4000,
};

typedef struct StagePool {
    pthread_mutex_t caller_mu;
    pthread_mutex_t wake_mu;
    pthread_cond_t work_cv;
    pthread_t workers[STAGE_MAX_THREADS];
    uint32_t helper_count;
    _Atomic uint64_t generation;
    _Atomic uint32_t remaining;
    _Atomic uint32_t parked;
    _Atomic uint64_t helper_faults;
    _Atomic bool stopping;
    uint8_t *dst;
    const uint8_t *src;
    size_t total_bytes;
    uint32_t total_threads;
} StagePool;

typedef struct WorkerArg {
    StagePool *pool;
    uint32_t tid;
} WorkerArg;

static StagePool g_pools[STAGE_NUM_POOLS] = {
    {
        .caller_mu = PTHREAD_MUTEX_INITIALIZER,
        .wake_mu = PTHREAD_MUTEX_INITIALIZER,
        .work_cv = PTHREAD_COND_INITIALIZER,
    },
    {
        .caller_mu = PTHREAD_MUTEX_INITIALIZER,
        .wake_mu = PTHREAD_MUTEX_INITIALIZER,
        .work_cv = PTHREAD_COND_INITIALIZER,
    },
};

static WorkerArg g_worker_args[STAGE_NUM_POOLS][STAGE_MAX_THREADS];
static _Atomic uint32_t g_configured_threads = 0;
static _Atomic int g_avx2_state = 0; /* 0=unchecked, 1=yes, 2=no */
static pthread_key_t g_fault_key;
static pthread_once_t g_fault_key_once = PTHREAD_ONCE_INIT;
static bool g_fault_key_ready = false;

static void create_fault_key(void) {
    g_fault_key_ready = pthread_key_create(&g_fault_key, NULL) == 0;
}

static void record_helper_faults(uint64_t faults) {
    pthread_once(&g_fault_key_once, create_fault_key);
    if (g_fault_key_ready) {
        pthread_setspecific(g_fault_key, (void *)(uintptr_t)faults);
    }
}

uint64_t stage_copy_take_helper_faults(void) {
    pthread_once(&g_fault_key_once, create_fault_key);
    if (!g_fault_key_ready) {
        return 0;
    }
    uint64_t faults = (uint64_t)(uintptr_t)pthread_getspecific(g_fault_key);
    if (faults) {
        pthread_setspecific(g_fault_key, NULL);
    }
    return faults;
}

static uint64_t thread_major_faults(void) {
    struct rusage usage;
    return getrusage(RUSAGE_THREAD, &usage) == 0 ? (uint64_t)usage.ru_majflt : 0;
}

static bool detect_avx2_cpuid(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) < 7) {
        return false;
    }
    __cpuid(1, eax, ebx, ecx, edx);
    const unsigned int osxsave_avx = (1u << 27) | (1u << 28);
    if ((ecx & osxsave_avx) != osxsave_avx) {
        return false;
    }
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 6u) != 6u) {
        return false;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0;
}

static bool cpu_has_avx2(void) {
    int st = atomic_load_explicit(&g_avx2_state, memory_order_relaxed);
    if (st != 0) {
        return st == 1;
    }
    bool supported = detect_avx2_cpuid();
    atomic_store_explicit(&g_avx2_state, supported ? 1 : 2, memory_order_relaxed);
    return supported;
}

__attribute__((target("avx2")))
static void copy_nt_avx2(uint8_t *dst, const uint8_t *src, size_t bytes) {
    size_t i = 0;
    for (; i + 128 <= bytes; i += 128) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(src + i + 32));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(src + i + 64));
        __m256i v3 = _mm256_loadu_si256((const __m256i *)(src + i + 96));
        _mm256_stream_si256((__m256i *)(dst + i), v0);
        _mm256_stream_si256((__m256i *)(dst + i + 32), v1);
        _mm256_stream_si256((__m256i *)(dst + i + 64), v2);
        _mm256_stream_si256((__m256i *)(dst + i + 96), v3);
    }
    if (i < bytes) {
        memcpy(dst + i, src + i, bytes - i);
    }
    _mm_sfence();
}

static void copy_slice_single(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) {
        return;
    }
    if (bytes >= STAGE_NT_MIN_BYTES && (((uintptr_t)dst & 31u) == 0) && cpu_has_avx2()) {
        copy_nt_avx2((uint8_t *)dst, (const uint8_t *)src, bytes);
        return;
    }
    memcpy(dst, src, bytes);
}

static void run_pool_slice(const StagePool *pool, uint32_t tid) {
    size_t n = pool->total_bytes;
    size_t t = (size_t)pool->total_threads;
    size_t chunk = ((n + t - 1) / t + 127u) & ~(size_t)127u;
    size_t off = (size_t)tid * chunk;
    if (off >= n) {
        return;
    }
    size_t len = n - off;
    if (len > chunk) {
        len = chunk;
    }
    copy_slice_single(pool->dst + off, pool->src + off, len);
}

static bool wait_for_generation(StagePool *pool, uint64_t seen) {
    for (int spin = 0; spin < STAGE_SPIN_ITERS; ++spin) {
        if (atomic_load_explicit(&pool->generation, memory_order_acquire) != seen) {
            return true;
        }
        if (atomic_load_explicit(&pool->stopping, memory_order_acquire)) {
            return false;
        }
        _mm_pause();
    }
    pthread_mutex_lock(&pool->wake_mu);
    atomic_fetch_add_explicit(&pool->parked, 1, memory_order_seq_cst);
    while (!atomic_load_explicit(&pool->stopping, memory_order_acquire) &&
           atomic_load_explicit(&pool->generation, memory_order_seq_cst) == seen) {
        pthread_cond_wait(&pool->work_cv, &pool->wake_mu);
    }
    atomic_fetch_sub_explicit(&pool->parked, 1, memory_order_relaxed);
    bool keep_going = !atomic_load_explicit(&pool->stopping, memory_order_acquire);
    pthread_mutex_unlock(&pool->wake_mu);
    return keep_going;
}

static void *stage_worker_main(void *raw) {
    WorkerArg *arg = (WorkerArg *)raw;
    StagePool *pool = arg->pool;
    uint32_t tid = arg->tid;
    uint64_t seen = 0;
    for (;;) {
        if (!wait_for_generation(pool, seen)) {
            return NULL;
        }
        seen = atomic_load_explicit(&pool->generation, memory_order_acquire);
        uint64_t before = thread_major_faults();
        run_pool_slice(pool, tid);
        uint64_t after = thread_major_faults();
        if (after > before) {
            atomic_fetch_add_explicit(&pool->helper_faults, after - before, memory_order_relaxed);
        }
        atomic_fetch_sub_explicit(&pool->remaining, 1, memory_order_release);
    }
}

static uint32_t clamp_threads(uint32_t req) {
    if (req < 1) {
        return 1;
    }
    if (req > STAGE_MAX_THREADS) {
        return STAGE_MAX_THREADS;
    }
    return req;
}

uint32_t stage_copy_get_threads(void) {
    uint32_t t = atomic_load_explicit(&g_configured_threads, memory_order_acquire);
    if (t != 0) {
        return t;
    }
    uint32_t target = STAGE_DEFAULT_THREADS;
    const char *env = getenv("ASM_STAGE_THREADS");
    if (env && env[0] != '\0') {
        char *end = NULL;
        unsigned long parsed = strtoul(env, &end, 10);
        if (end && *end == '\0') {
            target = clamp_threads((uint32_t)parsed);
        }
    }
    atomic_store_explicit(&g_configured_threads, target, memory_order_release);
    return target;
}

static void stop_pool_locked(StagePool *pool) {
    if (pool->helper_count == 0) {
        return;
    }
    pthread_mutex_lock(&pool->wake_mu);
    atomic_store_explicit(&pool->stopping, true, memory_order_release);
    pthread_cond_broadcast(&pool->work_cv);
    pthread_mutex_unlock(&pool->wake_mu);

    for (uint32_t i = 0; i < pool->helper_count; ++i) {
        pthread_join(pool->workers[i], NULL);
    }
    pool->helper_count = 0;
    atomic_store_explicit(&pool->stopping, false, memory_order_release);
    atomic_store_explicit(&pool->generation, 0, memory_order_release);
}

static uint32_t ensure_pool_helpers_locked(StagePool *pool, int pool_idx, uint32_t total_threads) {
    uint32_t want = total_threads > 1 ? total_threads - 1 : 0;
    if (pool->helper_count == want) {
        return want;
    }
    stop_pool_locked(pool);
    for (uint32_t i = 0; i < want; ++i) {
        g_worker_args[pool_idx][i].pool = pool;
        g_worker_args[pool_idx][i].tid = i + 1;
        if (pthread_create(&pool->workers[i], NULL, stage_worker_main, &g_worker_args[pool_idx][i]) != 0) {
            break;
        }
        pool->helper_count++;
    }
    return pool->helper_count;
}

void stage_copy_set_threads(uint32_t threads) {
    uint32_t clamped = clamp_threads(threads);
    atomic_store_explicit(&g_configured_threads, clamped, memory_order_release);
    for (int i = 0; i < STAGE_NUM_POOLS; ++i) {
        pthread_mutex_lock(&g_pools[i].caller_mu);
        stop_pool_locked(&g_pools[i]);
        pthread_mutex_unlock(&g_pools[i].caller_mu);
    }
}

void stage_copy_shutdown(void) {
    for (int i = 0; i < STAGE_NUM_POOLS; ++i) {
        pthread_mutex_lock(&g_pools[i].caller_mu);
        stop_pool_locked(&g_pools[i]);
        pthread_mutex_unlock(&g_pools[i].caller_mu);
    }
}

static StagePool *try_acquire_pool(int *out_idx) {
    for (int i = 0; i < STAGE_NUM_POOLS; ++i) {
        if (pthread_mutex_trylock(&g_pools[i].caller_mu) == 0) {
            *out_idx = i;
            return &g_pools[i];
        }
    }
    return NULL;
}

void stage_copy_parallel(void *dst, const void *src, size_t bytes) {
    if (!dst || !src || bytes == 0) {
        return;
    }
    uint32_t threads = stage_copy_get_threads();
    if (threads <= 1 || bytes < STAGE_PARALLEL_MIN_BYTES) {
        copy_slice_single(dst, src, bytes);
        return;
    }

    int pool_idx = 0;
    StagePool *pool = try_acquire_pool(&pool_idx);
    if (!pool) {
        copy_slice_single(dst, src, bytes);
        return;
    }

    uint32_t helpers = ensure_pool_helpers_locked(pool, pool_idx, threads);
    if (helpers == 0) {
        pthread_mutex_unlock(&pool->caller_mu);
        copy_slice_single(dst, src, bytes);
        return;
    }

    pool->dst = (uint8_t *)dst;
    pool->src = (const uint8_t *)src;
    pool->total_bytes = bytes;
    pool->total_threads = helpers + 1;
    atomic_store_explicit(&pool->helper_faults, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->remaining, helpers, memory_order_release);
    atomic_fetch_add_explicit(&pool->generation, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->parked, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&pool->wake_mu);
        pthread_cond_broadcast(&pool->work_cv);
        pthread_mutex_unlock(&pool->wake_mu);
    }

    run_pool_slice(pool, 0);

    while (atomic_load_explicit(&pool->remaining, memory_order_acquire) > 0) {
        _mm_pause();
    }

    uint64_t faults = atomic_load_explicit(&pool->helper_faults, memory_order_relaxed);
    pthread_mutex_unlock(&pool->caller_mu);
    if (faults) {
        record_helper_faults(faults);
    }
}
