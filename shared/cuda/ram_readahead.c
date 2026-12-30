/* Asynchronous 128 KiB-chunked MADV_WILLNEED readahead worker. */
#define _POSIX_C_SOURCE 200809L
#include "ram_readahead.h"

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    RAM_RA_MADV_WILLNEED = 3,
    RAM_RA_QUEUE_CAP = 1024,
    RAM_RA_QUEUE_MASK = RAM_RA_QUEUE_CAP - 1
};

typedef struct {
    void *addr;
    size_t len;
} RaJob;

/* Provided by syscalls.asm; keeping this symbol lets unit tests wrap it. */
extern int64_t sys_madvise(void *addr, size_t len, int advice);

static pthread_mutex_t g_ra_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_ra_work_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_ra_idle_cv = PTHREAD_COND_INITIALIZER;
static pthread_t g_ra_thread;
static RaJob g_ra_ring[RAM_RA_QUEUE_CAP];
static uint32_t g_ra_head = 0;
static uint32_t g_ra_tail = 0;
static uint32_t g_ra_count = 0;
static int g_ra_started = 0;
static int g_ra_failed = 0;
static int g_ra_sync_checked = 0;
static int g_ra_sync_mode = 0;
static int g_ra_stop = 0;
static int g_ra_busy = 0;
static int g_ra_waiting = 0;

static void advise_chunked(void *addr, size_t len)
{
    uint8_t *cursor = (uint8_t *)addr;
    size_t remaining = len;

    while (remaining > 0) {
        size_t chunk = remaining < RAM_READAHEAD_CHUNK_BYTES
                           ? remaining
                           : (size_t)RAM_READAHEAD_CHUNK_BYTES;
        (void)sys_madvise(cursor, chunk, RAM_RA_MADV_WILLNEED);
        cursor += chunk;
        remaining -= chunk;
    }
}

static void *ra_worker_main(void *unused)
{
    (void)unused;
    pthread_mutex_lock(&g_ra_lock);
    for (;;) {
        while (g_ra_count == 0 && !g_ra_stop) {
            g_ra_waiting = 1;
            pthread_cond_wait(&g_ra_work_cv, &g_ra_lock);
            g_ra_waiting = 0;
        }
        if (g_ra_count == 0 && g_ra_stop)
            break;

        RaJob job = g_ra_ring[g_ra_head];
        g_ra_head = (g_ra_head + 1U) & RAM_RA_QUEUE_MASK;
        g_ra_count--;
        g_ra_busy = 1;
        pthread_mutex_unlock(&g_ra_lock);

        advise_chunked(job.addr, job.len);

        pthread_mutex_lock(&g_ra_lock);
        g_ra_busy = 0;
        if (g_ra_count == 0)
            pthread_cond_broadcast(&g_ra_idle_cv);
    }
    pthread_mutex_unlock(&g_ra_lock);
    return NULL;
}

static int ensure_worker_locked(void)
{
    if (!g_ra_sync_checked) {
        const char *env = getenv("ASM_RA_SYNC");
        g_ra_sync_mode = (env && env[0] == '1' && env[1] == '\0') ? 1 : 0;
        g_ra_sync_checked = 1;
    }
    if (g_ra_sync_mode || g_ra_failed)
        return 0;
    if (g_ra_started)
        return 1;

    g_ra_stop = 0;
    if (pthread_create(&g_ra_thread, NULL, ra_worker_main, NULL) != 0) {
        g_ra_failed = 1;
        return 0;
    }
    g_ra_started = 1;
    return 1;
}

void ram_readahead_submit(void *addr, size_t len)
{
    if (!addr || len == 0)
        return;

    pthread_mutex_lock(&g_ra_lock);
    if (!ensure_worker_locked()) {
        pthread_mutex_unlock(&g_ra_lock);
        advise_chunked(addr, len);
        return;
    }

    /* Drop the oldest stale hint if saturated so callers never stall. */
    if (g_ra_count == RAM_RA_QUEUE_CAP) {
        g_ra_head = (g_ra_head + 1U) & RAM_RA_QUEUE_MASK;
        g_ra_count--;
    }
    g_ra_ring[g_ra_tail].addr = addr;
    g_ra_ring[g_ra_tail].len = len;
    g_ra_tail = (g_ra_tail + 1U) & RAM_RA_QUEUE_MASK;
    g_ra_count++;
    if (g_ra_waiting)
        pthread_cond_signal(&g_ra_work_cv);
    pthread_mutex_unlock(&g_ra_lock);
}

void ram_readahead_drain(void)
{
    pthread_mutex_lock(&g_ra_lock);
    while (g_ra_started && (g_ra_count > 0 || g_ra_busy))
        pthread_cond_wait(&g_ra_idle_cv, &g_ra_lock);
    pthread_mutex_unlock(&g_ra_lock);
}

void ram_readahead_shutdown(void)
{
    pthread_t th;
    int join = 0;

    pthread_mutex_lock(&g_ra_lock);
    if (g_ra_started) {
        g_ra_stop = 1;
        pthread_cond_broadcast(&g_ra_work_cv);
        th = g_ra_thread;
        g_ra_started = 0;
        join = 1;
    }
    pthread_mutex_unlock(&g_ra_lock);

    if (join)
        pthread_join(th, NULL);

    pthread_mutex_lock(&g_ra_lock);
    g_ra_head = 0;
    g_ra_tail = 0;
    g_ra_count = 0;
    g_ra_busy = 0;
    g_ra_waiting = 0;
    g_ra_stop = 0;
    g_ra_failed = 0;
    pthread_mutex_unlock(&g_ra_lock);
}
