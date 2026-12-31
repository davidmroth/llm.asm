/* Locked RAM for experts the GPUs do not currently hold. */
#define _DEFAULT_SOURCE
#include "expert_locked_ram.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    LOCKED_LEAVE_BYTES = 0x200000000ULL,
    LOCKED_MAX_BYTES = 8ULL << 30, /* never pin tens of GiB beside the mmap slab */
    LOCKED_CHUNK_BYTES = 512ULL << 20,
    LOCKED_MAX_CHUNKS = 16,
    LOCKED_EMPTY_KEY = 0xFFFFFFFFu
};

struct locked_slot {
    uint32_t key;
    uint8_t occupied;
};

extern void *cuda_host_alloc(uint64_t bytes);
extern uint64_t sys_mem_available(void);
extern uint8_t *g_exp_host_base;
extern uint64_t g_exp_bundle_bytes;
extern uint32_t g_cfg_nlayers;
extern uint32_t g_cfg_nexp;
extern int32_t *g_exp_key_to_slot;

static int g_ready;
static uint32_t g_nslots;
static uint32_t g_nkeys;
static uint64_t g_bundle_bytes;
static uint8_t *g_chunks[LOCKED_MAX_CHUNKS];
static uint32_t g_chunk_slots;
static uint32_t g_nchunks;
static int32_t *g_key_to_slot;
static struct locked_slot *g_slots;
static uint64_t g_hits;
static uint64_t g_misses;
static uint64_t g_fallbacks;

static uint64_t locked_budget_bytes(void)
{
    uint64_t available = sys_mem_available();
    if (available <= LOCKED_LEAVE_BYTES)
        return 0;
    available -= LOCKED_LEAVE_BYTES;
    if (available > LOCKED_MAX_BYTES)
        available = LOCKED_MAX_BYTES;
    return available;
}

static int locked_key_of(const void *mmap_bundle, uint32_t *key_out)
{
    const uint8_t *base = g_exp_host_base;
    const uint8_t *bundle = mmap_bundle;
    uint64_t offset;
    uint64_t key;

    if (!base || !bundle || bundle < base || g_bundle_bytes == 0)
        return 0;
    offset = (uint64_t)(bundle - base);
    if (offset % g_bundle_bytes)
        return 0;
    key = offset / g_bundle_bytes;
    if (key >= g_nkeys)
        return 0;
    *key_out = (uint32_t)key;
    return 1;
}

static int locked_key_on_gpu(uint32_t key)
{
    if (!g_exp_key_to_slot || key >= g_nkeys)
        return 0;
    return g_exp_key_to_slot[key] >= 0;
}

static uint8_t *locked_slot_ptr(uint32_t slot)
{
    uint32_t chunk = slot / g_chunk_slots;
    uint32_t index = slot % g_chunk_slots;
    return g_chunks[chunk] + (uint64_t)index * g_bundle_bytes;
}

static void locked_unmap(uint32_t slot)
{
    uint32_t key = g_slots[slot].key;
    if (key < g_nkeys && g_key_to_slot[key] == (int32_t)slot)
        g_key_to_slot[key] = -1;
    g_slots[slot].occupied = 0;
    g_slots[slot].key = LOCKED_EMPTY_KEY;
}

static int32_t locked_find_free(void)
{
    uint32_t slot;
    for (slot = 0; slot < g_nslots; ++slot) {
        if (!g_slots[slot].occupied)
            return (int32_t)slot;
    }
    return -1;
}

static void locked_clear_chunks(void)
{
    g_nchunks = 0;
    g_nslots = 0;
    g_chunk_slots = 0;
    memset(g_chunks, 0, sizeof(g_chunks));
}

static int locked_alloc_chunks(uint64_t budget)
{
    uint64_t chunk_bytes = LOCKED_CHUNK_BYTES;
    g_chunk_slots = (uint32_t)(chunk_bytes / g_bundle_bytes);
    if (g_chunk_slots == 0)
        return 0;
    chunk_bytes = (uint64_t)g_chunk_slots * g_bundle_bytes;
    while (budget >= g_bundle_bytes && g_nchunks < LOCKED_MAX_CHUNKS) {
        uint64_t want = chunk_bytes;
        uint8_t *chunk;
        uint32_t slots;
        if (want > budget)
            want = (budget / g_bundle_bytes) * g_bundle_bytes;
        if (want < g_bundle_bytes)
            break;
        chunk = cuda_host_alloc(want);
        if (!chunk)
            break;
        slots = (uint32_t)(want / g_bundle_bytes);
        g_chunks[g_nchunks++] = chunk;
        g_nslots += slots;
        budget -= want;
        if (slots < g_chunk_slots)
            break;
    }
    return g_nslots > 0;
}

static int locked_alloc_tables(void)
{
    uint32_t key;
    g_key_to_slot = malloc((size_t)g_nkeys * sizeof(int32_t));
    g_slots = calloc(g_nslots, sizeof(struct locked_slot));
    if (!g_key_to_slot || !g_slots)
        return 0;
    for (key = 0; key < g_nkeys; ++key)
        g_key_to_slot[key] = -1;
    for (key = 0; key < g_nslots; ++key)
        g_slots[key].key = LOCKED_EMPTY_KEY;
    return 1;
}

void expert_locked_ram_init(void)
{
    uint64_t budget;
    if (g_ready)
        return;
    if (!g_exp_host_base || g_exp_bundle_bytes == 0)
        return;
    if (g_cfg_nlayers == 0 || g_cfg_nexp == 0)
        return;
    g_bundle_bytes = g_exp_bundle_bytes;
    g_nkeys = g_cfg_nlayers * g_cfg_nexp;
    if (g_nkeys == 0 || g_nkeys / g_cfg_nexp != g_cfg_nlayers)
        return;
    budget = locked_budget_bytes();
    if (budget < g_bundle_bytes)
        return;
    if (!locked_alloc_chunks(budget) || !locked_alloc_tables()) {
        free(g_key_to_slot);
        free(g_slots);
        g_key_to_slot = NULL;
        g_slots = NULL;
        locked_clear_chunks();
        return;
    }
    g_ready = 1;
}

void expert_locked_ram_reset(void)
{
    free(g_key_to_slot);
    free(g_slots);
    g_key_to_slot = NULL;
    g_slots = NULL;
    g_ready = 0;
    g_nkeys = 0;
    g_bundle_bytes = 0;
    g_hits = 0;
    g_misses = 0;
    g_fallbacks = 0;
    locked_clear_chunks();
}

static void *locked_store(uint32_t key, const void *mmap_bundle)
{
    int32_t slot = locked_find_free();
    uint8_t *pinned;
    if (slot < 0)
        return NULL;
    pinned = locked_slot_ptr((uint32_t)slot);
    memcpy(pinned, mmap_bundle, g_bundle_bytes);
    g_slots[slot].occupied = 1;
    g_slots[slot].key = key;
    g_key_to_slot[key] = slot;
    return pinned;
}

void *expert_locked_ram_bind(const void *mmap_bundle)
{
    uint32_t key;
    int32_t slot;
    void *pinned;

    if (!g_ready)
        return NULL;
    if (!locked_key_of(mmap_bundle, &key)) {
        g_fallbacks++;
        return NULL;
    }
    if (locked_key_on_gpu(key)) {
        g_fallbacks++;
        return NULL;
    }
    slot = g_key_to_slot[key];
    if (slot >= 0) {
        g_hits++;
        return locked_slot_ptr((uint32_t)slot);
    }
    g_misses++;
    pinned = locked_store(key, mmap_bundle);
    if (!pinned) {
        g_fallbacks++;
        return NULL;
    }
    return pinned;
}

void expert_locked_ram_note_gpu_admit(uint32_t key)
{
    int32_t slot;
    if (!g_ready || key >= g_nkeys)
        return;
    slot = g_key_to_slot[key];
    if (slot >= 0)
        locked_unmap((uint32_t)slot);
}

void expert_locked_ram_note_gpu_evict(uint32_t key, const void *mmap_bundle)
{
    uint32_t parsed = 0;
    if (!g_ready || key >= g_nkeys || !mmap_bundle)
        return;
    if (!locked_key_of(mmap_bundle, &parsed) || parsed != key)
        return;
    if (g_key_to_slot[key] >= 0)
        return;
    (void)locked_store(key, mmap_bundle);
}

int expert_locked_ram_enabled(void)
{
    return g_ready;
}

uint64_t expert_locked_ram_budget_bytes(void)
{
    return locked_budget_bytes();
}

uint64_t expert_locked_ram_hits(void)
{
    return g_hits;
}

uint64_t expert_locked_ram_misses(void)
{
    return g_misses;
}

uint64_t expert_locked_ram_fallbacks(void)
{
    return g_fallbacks;
}
