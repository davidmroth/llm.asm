/* Background decode disk-read preparation worker. */
#define _POSIX_C_SOURCE 200809L
#include "ram_decode_prep.h"

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern uint32_t g_cfg_nlayers;
extern uint32_t g_cfg_nexp;
extern uint8_t *g_exp_host_base;
extern uint64_t g_exp_bundle_bytes;
extern uint32_t g_ram_lookahead;
extern void expert_ram_prefetch_layer(void *layer, unsigned index);

static pthread_mutex_t g_state_lock;
static pthread_once_t g_state_once = PTHREAD_ONCE_INIT;

static pthread_mutex_t g_prep_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_prep_work_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_prep_idle_cv = PTHREAD_COND_INITIALIZER;
static pthread_t g_prep_thread;
static int g_prep_started = 0;
static int g_prep_failed = 0;
static int g_prep_stop = 0;
static int g_prep_busy = 0;
static int g_prep_waiting = 0;
static int g_prep_sync_checked = 0;
static int g_prep_sync_mode = 0;
static uint32_t g_prep_generation = 1;
static uint8_t g_prep_requested[RAM_PREP_MAX_LAYERS];
static uint8_t g_prep_done[RAM_PREP_MAX_LAYERS];

static pthread_mutex_t g_resident_lock = PTHREAD_MUTEX_INITIALIZER;
static uint32_t *g_resident_gen = NULL;
static uint32_t g_resident_keys = 0;

static void init_state_lock(void)
{
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&g_state_lock, &attr);
    pthread_mutexattr_destroy(&attr);
}

void ram_state_lock(void)
{
    pthread_once(&g_state_once, init_state_lock);
    pthread_mutex_lock(&g_state_lock);
}

void ram_state_unlock(void)
{
    pthread_mutex_unlock(&g_state_lock);
}

static int resident_index(const void *bundle, uint32_t *index_out)
{
    uint64_t bundle_bytes = g_exp_bundle_bytes;
    uint32_t nlayers = g_cfg_nlayers;
    uint32_t nexp = g_cfg_nexp;
    uintptr_t base;
    uintptr_t addr;
    uint64_t offset;
    uint64_t key_count;

    if (!bundle || !g_exp_host_base || bundle_bytes == 0 || nlayers == 0 || nexp == 0)
        return 0;
    base = (uintptr_t)g_exp_host_base;
    addr = (uintptr_t)bundle;
    if (addr < base)
        return 0;
    offset = (uint64_t)(addr - base);
    if (offset % bundle_bytes != 0)
        return 0;
    key_count = (uint64_t)nlayers * (uint64_t)nexp;
    if (offset / bundle_bytes >= key_count || key_count > UINT32_MAX)
        return 0;
    *index_out = (uint32_t)(offset / bundle_bytes);
    return 1;
}

static int ensure_resident_table_locked(void)
{
    uint64_t keys = (uint64_t)g_cfg_nlayers * (uint64_t)g_cfg_nexp;
    uint32_t *grown;

    if (keys == 0 || keys > UINT32_MAX)
        return 0;
    if (g_resident_gen && g_resident_keys == (uint32_t)keys)
        return 1;
    grown = (uint32_t *)calloc((size_t)keys, sizeof(uint32_t));
    if (!grown)
        return 0;
    free(g_resident_gen);
    g_resident_gen = grown;
    g_resident_keys = (uint32_t)keys;
    return 1;
}

static uint32_t current_generation(void)
{
    uint32_t generation;

    pthread_mutex_lock(&g_prep_lock);
    generation = g_prep_generation;
    pthread_mutex_unlock(&g_prep_lock);
    return generation;
}

void ram_resident_remember(const void *bundle)
{
    uint32_t index = 0;
    uint32_t generation;

    if (!resident_index(bundle, &index))
        return;
    generation = current_generation();
    pthread_mutex_lock(&g_resident_lock);
    if (ensure_resident_table_locked() && index < g_resident_keys)
        g_resident_gen[index] = generation;
    pthread_mutex_unlock(&g_resident_lock);
}

int ram_resident_known(const void *bundle)
{
    uint32_t index = 0;
    uint32_t stored;
    uint32_t generation;
    int known = 0;

    if (!resident_index(bundle, &index))
        return 0;
    generation = current_generation();
    pthread_mutex_lock(&g_resident_lock);
    if (g_resident_gen && index < g_resident_keys) {
        stored = g_resident_gen[index];
        if (stored != 0 && generation >= stored)
            known = (generation - stored) < RAM_RESIDENT_TTL_TOKENS;
    }
    pthread_mutex_unlock(&g_resident_lock);
    return known;
}

void ram_resident_forget(const void *bundle)
{
    uint32_t index = 0;

    if (!resident_index(bundle, &index))
        return;
    pthread_mutex_lock(&g_resident_lock);
    if (g_resident_gen && index < g_resident_keys)
        g_resident_gen[index] = 0;
    pthread_mutex_unlock(&g_resident_lock);
}

void ram_resident_forget_all(void)
{
    pthread_mutex_lock(&g_resident_lock);
    if (g_resident_gen && g_resident_keys)
        memset(g_resident_gen, 0, (size_t)g_resident_keys * sizeof(uint32_t));
    pthread_mutex_unlock(&g_resident_lock);
}

static int layer_in_range(uint32_t layer)
{
    return layer < g_cfg_nlayers && layer < RAM_PREP_MAX_LAYERS;
}

static int next_requested_locked(uint32_t *layer_out)
{
    uint32_t layer;
    uint32_t nlayers = g_cfg_nlayers;

    if (nlayers > RAM_PREP_MAX_LAYERS)
        nlayers = RAM_PREP_MAX_LAYERS;
    for (layer = 0; layer < nlayers; ++layer) {
        if (g_prep_requested[layer] && !g_prep_done[layer]) {
            *layer_out = layer;
            return 1;
        }
    }
    return 0;
}

static void prepare_layer(uint32_t layer)
{
    expert_ram_prefetch_layer(NULL, layer);
}

static void run_pending_inline(void)
{
    uint32_t layer;

    for (;;) {
        pthread_mutex_lock(&g_prep_lock);
        if (!next_requested_locked(&layer)) {
            pthread_mutex_unlock(&g_prep_lock);
            return;
        }
        pthread_mutex_unlock(&g_prep_lock);
        prepare_layer(layer);
        pthread_mutex_lock(&g_prep_lock);
        if (layer_in_range(layer))
            g_prep_done[layer] = 1;
        pthread_cond_broadcast(&g_prep_idle_cv);
        pthread_mutex_unlock(&g_prep_lock);
    }
}

static void *prep_worker_main(void *unused)
{
    (void)unused;
    pthread_mutex_lock(&g_prep_lock);
    for (;;) {
        uint32_t layer = 0;
        while (!g_prep_stop && !next_requested_locked(&layer)) {
            g_prep_waiting = 1;
            pthread_cond_wait(&g_prep_work_cv, &g_prep_lock);
            g_prep_waiting = 0;
        }
        if (g_prep_stop && !next_requested_locked(&layer))
            break;
        g_prep_busy = 1;
        pthread_mutex_unlock(&g_prep_lock);

        prepare_layer(layer);

        pthread_mutex_lock(&g_prep_lock);
        if (layer_in_range(layer))
            g_prep_done[layer] = 1;
        g_prep_busy = 0;
        pthread_cond_broadcast(&g_prep_idle_cv);
    }
    pthread_mutex_unlock(&g_prep_lock);
    return NULL;
}

static int prep_is_idle_locked(void)
{
    uint32_t layer;

    if (g_prep_busy)
        return 0;
    return !next_requested_locked(&layer);
}

static int ensure_worker_locked(void)
{
    if (!g_prep_sync_checked) {
        const char *env = getenv("ASM_RAM_PREP_SYNC");
        g_prep_sync_mode = (env && env[0] == '1' && env[1] == '\0') ? 1 : 0;
        g_prep_sync_checked = 1;
    }
    if (g_prep_sync_mode || g_prep_failed)
        return 0;
    if (g_prep_started)
        return 1;
    g_prep_stop = 0;
    if (pthread_create(&g_prep_thread, NULL, prep_worker_main, NULL) != 0) {
        g_prep_failed = 1;
        return 0;
    }
    g_prep_started = 1;
    return 1;
}

static void mark_window_locked(uint32_t layer)
{
    uint32_t lookahead = g_ram_lookahead;
    uint32_t step;
    uint32_t target;

    if (!layer_in_range(layer))
        return;
    if (!g_prep_done[layer])
        g_prep_requested[layer] = 1;
    for (step = 1; step <= lookahead; ++step) {
        target = layer + step;
        if (!layer_in_range(target))
            break;
        if (!g_prep_done[target])
            g_prep_requested[target] = 1;
    }
}

void ram_decode_prep_submit(uint32_t layer)
{
    int inline_prep;

    pthread_mutex_lock(&g_prep_lock);
    mark_window_locked(layer);
    inline_prep = !ensure_worker_locked();
    if (!inline_prep && g_prep_waiting)
        pthread_cond_signal(&g_prep_work_cv);
    pthread_mutex_unlock(&g_prep_lock);

    if (inline_prep)
        run_pending_inline();
}

void ram_decode_prep_wait(uint32_t layer)
{
    pthread_mutex_lock(&g_prep_lock);
    if (layer_in_range(layer)) {
        while (g_prep_requested[layer] && !g_prep_done[layer])
            pthread_cond_wait(&g_prep_idle_cv, &g_prep_lock);
    }
    pthread_mutex_unlock(&g_prep_lock);
}

void ram_decode_prep_drain(void)
{
    pthread_mutex_lock(&g_prep_lock);
    while (g_prep_started && !prep_is_idle_locked())
        pthread_cond_wait(&g_prep_idle_cv, &g_prep_lock);
    pthread_mutex_unlock(&g_prep_lock);
}

static void reset_layer_flags_locked(void)
{
    memset(g_prep_requested, 0, sizeof(g_prep_requested));
    memset(g_prep_done, 0, sizeof(g_prep_done));
}

void ram_decode_prep_begin(void)
{
    ram_decode_prep_drain();
    pthread_mutex_lock(&g_prep_lock);
    g_prep_generation++;
    if (g_prep_generation == 0)
        g_prep_generation = 1;
    reset_layer_flags_locked();
    pthread_mutex_unlock(&g_prep_lock);
}

void ram_decode_prep_begin_prefill(void)
{
    ram_decode_prep_drain();
    pthread_mutex_lock(&g_prep_lock);
    reset_layer_flags_locked();
    pthread_mutex_unlock(&g_prep_lock);
    ram_resident_forget_all();
}

void ram_decode_prep_shutdown(void)
{
    pthread_t thread;
    int join = 0;

    ram_decode_prep_drain();
    pthread_mutex_lock(&g_prep_lock);
    if (g_prep_started) {
        g_prep_stop = 1;
        pthread_cond_broadcast(&g_prep_work_cv);
        thread = g_prep_thread;
        g_prep_started = 0;
        join = 1;
    }
    pthread_mutex_unlock(&g_prep_lock);

    if (join)
        pthread_join(thread, NULL);

    pthread_mutex_lock(&g_prep_lock);
    g_prep_busy = 0;
    g_prep_waiting = 0;
    g_prep_stop = 0;
    g_prep_failed = 0;
    reset_layer_flags_locked();
    pthread_mutex_unlock(&g_prep_lock);
    ram_resident_forget_all();
}
