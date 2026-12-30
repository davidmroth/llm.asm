#define _GNU_SOURCE
#include "ple_parallel.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

/* Matches model_format.inc PLEH_* offsets exactly. */
typedef struct PleHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t ngram_heads;
    uint32_t head_dim;
    uint32_t eos_id;
    uint32_t reserved;
    uint64_t multipliers[3];
    uint64_t pad_mult;
    uint64_t vocab_sizes[16];
    uint64_t offsets[16];
    uint64_t table_off;
} PleHeader;

_Static_assert(offsetof(PleHeader, heads_per_ngram) == 12, "PLEH_HEADS_PER_NGRAM");
_Static_assert(offsetof(PleHeader, ngram_heads) == 16, "PLEH_NGRAM_HEADS");
_Static_assert(offsetof(PleHeader, head_dim) == 20, "PLEH_HEAD_DIM");
_Static_assert(offsetof(PleHeader, multipliers) == 32, "PLEH_MULTIPLIERS");
_Static_assert(offsetof(PleHeader, vocab_sizes) == 64, "PLEH_VOCAB_SIZES");
_Static_assert(offsetof(PleHeader, offsets) == 192, "PLEH_OFFSETS");
_Static_assert(offsetof(PleHeader, table_off) == 320, "PLEH_TABLE_OFF");

enum {
    PLE_MAX_HEADS = 16,
    PLE_DEFAULT_THREADS = 32,
    PLE_MAX_THREADS = 64,
    PLE_SMALL_ITEM_LIMIT = 256,
    PLE_CHUNK_HEADS = 4,
};

extern const void *g_ple_base;
extern const uint16_t *g_ple_table;
extern uint64_t g_prev_tok1;
extern uint64_t g_prev_tok2;
extern void host_lookup_ple_into(uint32_t token_id, float *dst);

typedef struct PleJob {
    const PleHeader *hdr;
    const uint16_t *table;
    const uint32_t *tok_ids;
    float *dst;
    uint64_t init_prev1;
    uint64_t init_prev2;
    uint32_t count;
    uint32_t hidden;
    uint32_t ngram_heads;
    uint32_t heads_per_ngram;
    uint32_t head_dim;
    uint32_t total_items;
    uint32_t grain;
    _Atomic uint32_t next_item;
    _Atomic uint64_t faults;
} PleJob;

typedef struct PlePool {
    pthread_mutex_t mu;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    pthread_t workers[PLE_MAX_THREADS];
    uint32_t worker_count;
    uint32_t configured_threads;
    uint64_t generation;
    uint32_t active_workers;
    bool stopping;
    PleJob *current_job;
} PlePool;

static PlePool g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .work_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
};

static _Atomic uint64_t g_ple_calls = 0;
static _Atomic uint64_t g_ple_tokens = 0;
static _Atomic uint64_t g_ple_wall_ns = 0;
static _Atomic uint64_t g_ple_major_faults = 0;
static _Atomic uint32_t g_ple_last_threads = 1;

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t thread_major_faults(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_THREAD, &ru) != 0) {
        return 0;
    }
    return (uint64_t)ru.ru_majflt;
}

float ple_fp16_to_f32(uint16_t bits) {
    uint32_t mag = (uint32_t)(bits & 0x7FFFu);
    if (mag == 0) {
        return 0.0f;
    }
    uint32_t exp = mag >> 10;
    if (exp == 0) {
        return 0.0f;
    }
    uint32_t sign = ((uint32_t)(bits & 0x8000u)) << 16;
    uint32_t out = sign | ((exp + 112u) << 23) | ((mag & 0x03FFu) << 13);
    float value;
    memcpy(&value, &out, sizeof(value));
    return value;
}

static bool header_valid(const PleHeader *hdr, uint32_t hidden) {
    if (!hdr || hdr->ngram_heads == 0 || hdr->ngram_heads > PLE_MAX_HEADS) {
        return false;
    }
    if (hdr->head_dim == 0 || hdr->heads_per_ngram > hdr->ngram_heads) {
        return false;
    }
    if ((uint64_t)hdr->ngram_heads * (uint64_t)hdr->head_dim > (uint64_t)hidden) {
        return false;
    }
    for (uint32_t h = 0; h < hdr->ngram_heads; ++h) {
        if (hdr->vocab_sizes[h] == 0) {
            return false;
        }
    }
    return true;
}

static void token_history_at(
    const PleJob *job,
    uint32_t tok_idx,
    uint64_t *t0,
    uint64_t *t1,
    uint64_t *t2
) {
    *t0 = (uint64_t)job->tok_ids[tok_idx];
    if (tok_idx == 0) {
        *t1 = job->init_prev1;
        *t2 = job->init_prev2;
    } else if (tok_idx == 1) {
        *t1 = (uint64_t)job->tok_ids[0];
        *t2 = job->init_prev1;
    } else {
        *t1 = (uint64_t)job->tok_ids[tok_idx - 1];
        *t2 = (uint64_t)job->tok_ids[tok_idx - 2];
    }
}

static void expand_one_head(const PleJob *job, uint32_t tok_idx, uint32_t head_idx) {
    uint64_t t0, t1, t2;
    token_history_at(job, tok_idx, &t0, &t1, &t2);
    const PleHeader *hdr = job->hdr;
    uint64_t mixed = (t0 * hdr->multipliers[0]) ^ (t1 * hdr->multipliers[1]);
    if (head_idx >= job->heads_per_ngram) {
        mixed ^= t2 * hdr->multipliers[2];
    }
    uint64_t row = (mixed % hdr->vocab_sizes[head_idx]) + hdr->offsets[head_idx];
    const uint16_t *src = job->table + row * (uint64_t)job->head_dim;
    float *out = job->dst
        + (uint64_t)tok_idx * (uint64_t)job->hidden
        + (uint64_t)head_idx * (uint64_t)job->head_dim;
    for (uint32_t d = 0; d < job->head_dim; ++d) {
        out[d] = ple_fp16_to_f32(src[d]);
    }
}

static void execute_job_slice(PleJob *job) {
    uint64_t f0 = thread_major_faults();
    for (;;) {
        uint32_t start = atomic_fetch_add_explicit(
            &job->next_item, job->grain, memory_order_relaxed);
        if (start >= job->total_items) {
            break;
        }
        uint32_t end = start + job->grain;
        if (end > job->total_items) {
            end = job->total_items;
        }
        for (uint32_t item = start; item < end; ++item) {
            uint32_t tok_idx = item / job->ngram_heads;
            uint32_t head_idx = item % job->ngram_heads;
            expand_one_head(job, tok_idx, head_idx);
        }
    }
    uint64_t f1 = thread_major_faults();
    if (f1 > f0) {
        atomic_fetch_add_explicit(&job->faults, f1 - f0, memory_order_relaxed);
    }
}

static void *ple_worker_main(void *arg) {
    (void)arg;
    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.stopping && g_pool.generation == seen_gen) {
            pthread_cond_wait(&g_pool.work_cv, &g_pool.mu);
        }
        if (g_pool.stopping) {
            pthread_mutex_unlock(&g_pool.mu);
            return NULL;
        }
        seen_gen = g_pool.generation;
        PleJob *job = g_pool.current_job;
        pthread_mutex_unlock(&g_pool.mu);

        if (job) {
            execute_job_slice(job);
        }

        pthread_mutex_lock(&g_pool.mu);
        if (g_pool.active_workers > 0) {
            g_pool.active_workers--;
            if (g_pool.active_workers == 0) {
                pthread_cond_signal(&g_pool.done_cv);
            }
        }
        pthread_mutex_unlock(&g_pool.mu);
    }
}

static uint32_t clamp_threads(uint32_t requested) {
    if (requested < 1) {
        return 1;
    }
    if (requested > PLE_MAX_THREADS) {
        return PLE_MAX_THREADS;
    }
    return requested;
}

static uint32_t resolve_thread_count_locked(void) {
    if (g_pool.configured_threads != 0) {
        return g_pool.configured_threads;
    }
    uint32_t target = PLE_DEFAULT_THREADS;
    const char *env = getenv("ASM_PLE_THREADS");
    if (env && env[0] != '\0') {
        char *end = NULL;
        unsigned long parsed = strtoul(env, &end, 10);
        if (end && *end == '\0') {
            target = clamp_threads((uint32_t)parsed);
        }
    }
    g_pool.configured_threads = target;
    return target;
}

static void stop_workers_locked(void) {
    if (g_pool.worker_count == 0) {
        return;
    }
    g_pool.stopping = true;
    pthread_cond_broadcast(&g_pool.work_cv);
    uint32_t n = g_pool.worker_count;
    pthread_t handles[PLE_MAX_THREADS];
    memcpy(handles, g_pool.workers, n * sizeof(pthread_t));
    g_pool.worker_count = 0;
    pthread_mutex_unlock(&g_pool.mu);

    for (uint32_t i = 0; i < n; ++i) {
        pthread_join(handles[i], NULL);
    }

    pthread_mutex_lock(&g_pool.mu);
    g_pool.stopping = false;
}

void ple_stage_shutdown(void) {
    pthread_mutex_lock(&g_pool.mu);
    stop_workers_locked();
    pthread_mutex_unlock(&g_pool.mu);
}

void ple_stage_set_threads(uint32_t threads) {
    uint32_t clamped = clamp_threads(threads);
    pthread_mutex_lock(&g_pool.mu);
    if (g_pool.configured_threads != clamped) {
        stop_workers_locked();
        g_pool.configured_threads = clamped;
    }
    pthread_mutex_unlock(&g_pool.mu);
}

static uint32_t ensure_workers_locked(uint32_t total_threads) {
    uint32_t want_helpers = total_threads > 1 ? total_threads - 1 : 0;
    if (g_pool.worker_count == want_helpers) {
        return want_helpers;
    }
    stop_workers_locked();
    for (uint32_t i = 0; i < want_helpers; ++i) {
        if (pthread_create(&g_pool.workers[i], NULL, ple_worker_main, NULL) != 0) {
            break;
        }
        g_pool.worker_count++;
    }
    return g_pool.worker_count;
}

static void advance_token_history(const uint32_t *tok_ids, uint32_t count) {
    if (count == 1) {
        g_prev_tok2 = g_prev_tok1;
        g_prev_tok1 = (uint64_t)tok_ids[0];
    } else if (count >= 2) {
        g_prev_tok2 = (uint64_t)tok_ids[count - 2];
        g_prev_tok1 = (uint64_t)tok_ids[count - 1];
    }
}

/* Layouts the parallel path does not model keep the reference behavior. */
static void stage_serial(const uint32_t *tok_ids, uint32_t count, float *dst, uint32_t hidden) {
    for (uint32_t i = 0; i < count; ++i) {
        host_lookup_ple_into(tok_ids[i], dst + (size_t)i * hidden);
    }
}

void ple_stage_batch(const uint32_t *tok_ids, uint32_t count, float *dst, uint32_t hidden) {
    const PleHeader *hdr = (const PleHeader *)g_ple_base;
    const uint16_t *table = g_ple_table;
    if (!hdr || !table || !tok_ids || !dst || count == 0) {
        return;
    }
    if (!header_valid(hdr, hidden)) {
        stage_serial(tok_ids, count, dst, hidden);
        return;
    }

    uint64_t t_start = monotonic_ns();
    uint64_t init_prev1 = g_prev_tok1;
    uint64_t init_prev2 = g_prev_tok2;
    advance_token_history(tok_ids, count);

    uint32_t total_items = count * hdr->ngram_heads;
    uint32_t grain = total_items <= PLE_SMALL_ITEM_LIMIT ? 1u : (uint32_t)PLE_CHUNK_HEADS;
    PleJob job = {
        .hdr = hdr,
        .table = table,
        .tok_ids = tok_ids,
        .dst = dst,
        .init_prev1 = init_prev1,
        .init_prev2 = init_prev2,
        .count = count,
        .hidden = hidden,
        .ngram_heads = hdr->ngram_heads,
        .heads_per_ngram = hdr->heads_per_ngram,
        .head_dim = hdr->head_dim,
        .total_items = total_items,
        .grain = grain,
    };
    atomic_init(&job.next_item, 0);
    atomic_init(&job.faults, 0);

    pthread_mutex_lock(&g_pool.mu);
    uint32_t target_threads = resolve_thread_count_locked();
    uint32_t helpers = 0;
    if (target_threads > 1 && total_items > 1) {
        helpers = ensure_workers_locked(target_threads);
    }
    if (helpers > 0) {
        g_pool.current_job = &job;
        g_pool.active_workers = helpers;
        g_pool.generation++;
        pthread_cond_broadcast(&g_pool.work_cv);
        pthread_mutex_unlock(&g_pool.mu);

        execute_job_slice(&job);

        pthread_mutex_lock(&g_pool.mu);
        while (g_pool.active_workers > 0) {
            pthread_cond_wait(&g_pool.done_cv, &g_pool.mu);
        }
        g_pool.current_job = NULL;
        pthread_mutex_unlock(&g_pool.mu);
    } else {
        pthread_mutex_unlock(&g_pool.mu);
        execute_job_slice(&job);
    }

    uint64_t elapsed = monotonic_ns() - t_start;
    uint64_t faults = atomic_load_explicit(&job.faults, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_ple_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_ple_tokens, count, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_ple_wall_ns, elapsed, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_ple_major_faults, faults, memory_order_relaxed);
    atomic_store_explicit(&g_ple_last_threads, helpers + 1, memory_order_relaxed);
}

void ple_timing_reset(void) {
    atomic_store_explicit(&g_ple_calls, 0, memory_order_relaxed);
    atomic_store_explicit(&g_ple_tokens, 0, memory_order_relaxed);
    atomic_store_explicit(&g_ple_wall_ns, 0, memory_order_relaxed);
    atomic_store_explicit(&g_ple_major_faults, 0, memory_order_relaxed);
}

void ple_timing_snapshot(PleTiming *out) {
    if (!out) {
        return;
    }
    out->calls = atomic_load_explicit(&g_ple_calls, memory_order_relaxed);
    out->tokens = atomic_load_explicit(&g_ple_tokens, memory_order_relaxed);
    out->wall_ns = atomic_load_explicit(&g_ple_wall_ns, memory_order_relaxed);
    out->major_faults = atomic_load_explicit(&g_ple_major_faults, memory_order_relaxed);
    out->threads = atomic_load_explicit(&g_ple_last_threads, memory_order_relaxed);
}

void ple_timing_report_stderr(void) {
    PleTiming t;
    ple_timing_snapshot(&t);
    if (t.calls == 0 || t.tokens == 0) {
        return;
    }
    double ms = (double)t.wall_ns / 1e6;
    fprintf(
        stderr,
        "ple_stage calls=%llu tokens=%llu wall_ms=%.2f faults=%llu threads=%u\n",
        (unsigned long long)t.calls,
        (unsigned long long)t.tokens,
        ms,
        (unsigned long long)t.major_faults,
        t.threads
    );
}
