/* Bounded pinned host tier for routed Q4 expert bundles.
 * The expert slab is larger than RAM, so this module never pins the slab.
 * It keeps a decode-aware LRU of recently uploaded bundles in 512 MiB
 * pinned chunks and refuses to evict decode-hot slots during prefill. */
#define _DEFAULT_SOURCE
#include "expert_host_tier.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    TIER_LEAVE_BYTES = 0x200000000ULL, /* keep 8 GiB unlocked */
    TIER_MAX_BYTES = 8ULL << 30,       /* never repeat the 42 GiB prefix pin */
    TIER_CHUNK_BYTES = 512ULL << 20,
    TIER_MAX_CHUNKS = 16,
    TIER_EMPTY_KEY = 0xFFFFFFFFu
};

struct tier_slot {
    uint32_t key;
    uint32_t stamp;
    uint16_t inflight;
    uint8_t occupied;
    uint8_t decode_hot;
};

extern void *cuda_host_alloc(uint64_t bytes);
extern uint64_t sys_mem_available(void);

extern uint8_t *g_exp_host_base;
extern uint64_t g_exp_bundle_bytes;
extern uint32_t g_cfg_nlayers;
extern uint32_t g_cfg_nexp;

static int g_ready;
static int g_prefill;
static uint32_t g_stamp;
static uint32_t g_nslots;
static uint32_t g_nkeys;
static uint64_t g_bundle_bytes;
static uint8_t *g_chunks[TIER_MAX_CHUNKS];
static uint32_t g_chunk_slots;
static uint32_t g_nchunks;
static int32_t *g_key_to_slot;
static struct tier_slot *g_slots;
static uint64_t g_hits;
static uint64_t g_misses;
static uint64_t g_fallbacks;

static uint64_t tier_budget_bytes(void) {
    uint64_t available = sys_mem_available();
    if (available <= TIER_LEAVE_BYTES)
        return 0;
    available -= TIER_LEAVE_BYTES;
    if (available > TIER_MAX_BYTES)
        available = TIER_MAX_BYTES;
    return available;
}

static int tier_key_of(const void *mmap_bundle, uint32_t *key_out) {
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

static uint8_t *tier_slot_ptr(uint32_t slot) {
    uint32_t chunk = slot / g_chunk_slots;
    uint32_t index = slot % g_chunk_slots;
    return g_chunks[chunk] + (uint64_t)index * g_bundle_bytes;
}

static void tier_touch(uint32_t slot) {
    g_stamp++;
    if (g_stamp == 0)
        g_stamp = 1;
    g_slots[slot].stamp = g_stamp;
}

static int tier_can_evict(uint32_t slot) {
    const struct tier_slot *entry = &g_slots[slot];
    if (!entry->occupied || entry->inflight)
        return 0;
    if (g_prefill && entry->decode_hot)
        return 0;
    return 1;
}

static int32_t tier_find_victim(void) {
    int32_t victim = -1;
    uint32_t best = 0xFFFFFFFFu;
    uint32_t slot;
    for (slot = 0; slot < g_nslots; ++slot) {
        if (!g_slots[slot].occupied)
            return (int32_t)slot;
        if (!tier_can_evict(slot))
            continue;
        if (g_slots[slot].stamp < best) {
            best = g_slots[slot].stamp;
            victim = (int32_t)slot;
        }
    }
    return victim;
}

static void tier_unmap(uint32_t slot) {
    uint32_t key = g_slots[slot].key;
    if (key < g_nkeys && g_key_to_slot[key] == (int32_t)slot)
        g_key_to_slot[key] = -1;
    g_slots[slot].occupied = 0;
    g_slots[slot].decode_hot = 0;
    g_slots[slot].inflight = 0;
    g_slots[slot].key = TIER_EMPTY_KEY;
}

static int32_t tier_acquire_slot(void) {
    int32_t slot = tier_find_victim();
    if (slot < 0)
        return -1;
    if (g_slots[slot].occupied)
        tier_unmap((uint32_t)slot);
    return slot;
}

static void tier_clear_chunks(void) {
    /* Pinned chunks stay mapped for process lifetime, matching the unused
     * prefix-mirror path. A failed init simply leaves the tier disabled. */
    g_nchunks = 0;
    g_nslots = 0;
    g_chunk_slots = 0;
    memset(g_chunks, 0, sizeof(g_chunks));
}

static int tier_alloc_chunks(uint64_t budget) {
    uint64_t chunk_bytes = TIER_CHUNK_BYTES;
    g_chunk_slots = (uint32_t)(chunk_bytes / g_bundle_bytes);
    if (g_chunk_slots == 0)
        return 0;
    chunk_bytes = (uint64_t)g_chunk_slots * g_bundle_bytes;
    while (budget >= g_bundle_bytes && g_nchunks < TIER_MAX_CHUNKS) {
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

static int tier_alloc_tables(void) {
    uint32_t key;
    g_key_to_slot = malloc((size_t)g_nkeys * sizeof(int32_t));
    g_slots = calloc(g_nslots, sizeof(struct tier_slot));
    if (!g_key_to_slot || !g_slots)
        return 0;
    for (key = 0; key < g_nkeys; ++key)
        g_key_to_slot[key] = -1;
    for (key = 0; key < g_nslots; ++key)
        g_slots[key].key = TIER_EMPTY_KEY;
    return 1;
}

void expert_host_tier_init(void) {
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
    budget = tier_budget_bytes();
    if (budget < g_bundle_bytes)
        return;
    if (!tier_alloc_chunks(budget) || !tier_alloc_tables()) {
        free(g_key_to_slot);
        free(g_slots);
        g_key_to_slot = NULL;
        g_slots = NULL;
        tier_clear_chunks();
        return;
    }
    g_stamp = 1;
    g_ready = 1;
}

void expert_host_tier_reset(void) {
    free(g_key_to_slot);
    free(g_slots);
    g_key_to_slot = NULL;
    g_slots = NULL;
    g_ready = 0;
    g_prefill = 0;
    g_stamp = 0;
    g_nkeys = 0;
    g_bundle_bytes = 0;
    g_hits = 0;
    g_misses = 0;
    g_fallbacks = 0;
    tier_clear_chunks();
}

void expert_host_tier_begin_prefill(void) {
    g_prefill = 1;
}

void expert_host_tier_note_decode(void) {
    g_prefill = 0;
}

void expert_host_tier_retire(void) {
    uint32_t slot;
    if (!g_ready)
        return;
    for (slot = 0; slot < g_nslots; ++slot)
        g_slots[slot].inflight = 0;
}

static void *tier_bind_slot(uint32_t slot, uint32_t key) {
    struct tier_slot *entry = &g_slots[slot];
    if (entry->inflight < 0xFFFFu)
        entry->inflight++;
    if (!g_prefill)
        entry->decode_hot = 1;
    tier_touch(slot);
    g_key_to_slot[key] = (int32_t)slot;
    return tier_slot_ptr(slot);
}

void *expert_host_tier_bind(const void *mmap_bundle) {
    uint32_t key;
    int32_t slot;
    uint8_t *pinned;
    if (!g_ready)
        return NULL;
    if (!tier_key_of(mmap_bundle, &key)) {
        g_fallbacks++;
        return NULL;
    }
    slot = g_key_to_slot[key];
    if (slot >= 0) {
        g_hits++;
        return tier_bind_slot((uint32_t)slot, key);
    }
    g_misses++;
    slot = tier_acquire_slot();
    if (slot < 0) {
        g_fallbacks++;
        return NULL;
    }
    pinned = tier_slot_ptr((uint32_t)slot);
    memcpy(pinned, mmap_bundle, g_bundle_bytes);
    g_slots[slot].occupied = 1;
    g_slots[slot].key = key;
    g_slots[slot].decode_hot = 0;
    return tier_bind_slot((uint32_t)slot, key);
}

int expert_host_tier_enabled(void) {
    return g_ready;
}

uint64_t expert_host_tier_hits(void) {
    return g_hits;
}

uint64_t expert_host_tier_misses(void) {
    return g_misses;
}

uint64_t expert_host_tier_fallbacks(void) {
    return g_fallbacks;
}
