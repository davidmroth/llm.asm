/* Lock down host-tier hits, LRU eviction, inflight pins, and prefill guards. */
#include "expert_host_tier.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { LAYERS = 2, EXPERTS = 8, BUNDLE = 4096, KEYS = LAYERS * EXPERTS };

uint8_t *g_exp_host_base;
uint64_t g_exp_bundle_bytes = BUNDLE;
uint32_t g_cfg_nlayers = LAYERS;
uint32_t g_cfg_nexp = EXPERTS;

static uint64_t g_available = (8ULL << 30) + (BUNDLE * 4);
static int g_fail_pin;

uint64_t sys_mem_available(void) {
    return g_available;
}

void *cuda_host_alloc(uint64_t bytes) {
    void *chunk;
    if (g_fail_pin)
        return NULL;
    chunk = aligned_alloc(4096, (size_t)((bytes + 4095) & ~4095ULL));
    assert(chunk);
    memset(chunk, 0, (size_t)bytes);
    return chunk;
}

static uint8_t *bundle_at(unsigned key) {
    return g_exp_host_base + (uint64_t)key * BUNDLE;
}

static void reset_source(void) {
    unsigned key;
    if (!g_exp_host_base) {
        g_exp_host_base = aligned_alloc(4096, KEYS * BUNDLE);
        assert(g_exp_host_base);
    }
    for (key = 0; key < KEYS; ++key)
        memset(bundle_at(key), (int)(key + 1), BUNDLE);
}

static void fresh_tier(void) {
    expert_host_tier_reset();
    reset_source();
    expert_host_tier_init();
}

static void test_it_returns_null_when_pinning_fails(void) {
    g_fail_pin = 1;
    fresh_tier();
    assert(!expert_host_tier_enabled());
    assert(expert_host_tier_bind(bundle_at(0)) == NULL);
    g_fail_pin = 0;
}

static void test_it_hits_after_the_first_admit(void) {
    void *first;
    void *second;
    fresh_tier();
    assert(expert_host_tier_enabled());
    first = expert_host_tier_bind(bundle_at(3));
    assert(first);
    assert(memcmp(first, bundle_at(3), BUNDLE) == 0);
    second = expert_host_tier_bind(bundle_at(3));
    assert(second == first);
    assert(expert_host_tier_hits() >= 1);
    expert_host_tier_retire();
}

static void test_it_rejects_unaligned_or_foreign_pointers(void) {
    uint8_t foreign[BUNDLE];
    fresh_tier();
    assert(expert_host_tier_bind(bundle_at(1) + 16) == NULL);
    assert(expert_host_tier_bind(foreign) == NULL);
    assert(expert_host_tier_fallbacks() >= 2);
}

static void test_it_keeps_inflight_slots_during_eviction(void) {
    void *held;
    unsigned key;
    fresh_tier();
    held = expert_host_tier_bind(bundle_at(0));
    assert(held);
    for (key = 1; key < 4; ++key)
        assert(expert_host_tier_bind(bundle_at(key)));
    assert(expert_host_tier_bind(bundle_at(4)) == NULL);
    assert(memcmp(held, bundle_at(0), BUNDLE) == 0);
    expert_host_tier_retire();
    assert(expert_host_tier_bind(bundle_at(4)));
}

static void test_it_refuses_to_evict_decode_hot_slots_in_prefill(void) {
    void *hot;
    unsigned key;
    fresh_tier();
    expert_host_tier_note_decode();
    hot = expert_host_tier_bind(bundle_at(2));
    assert(hot);
    expert_host_tier_retire();
    expert_host_tier_begin_prefill();
    for (key = 0; key < KEYS; ++key) {
        if (key == 2)
            continue;
        expert_host_tier_bind(bundle_at(key));
        expert_host_tier_retire();
    }
    assert(expert_host_tier_bind(bundle_at(2)) == hot);
    assert(memcmp(hot, bundle_at(2), BUNDLE) == 0);
    expert_host_tier_retire();
    expert_host_tier_note_decode();
}

int main(void) {
    test_it_returns_null_when_pinning_fails();
    test_it_hits_after_the_first_admit();
    test_it_rejects_unaligned_or_foreign_pointers();
    test_it_keeps_inflight_slots_during_eviction();
    test_it_refuses_to_evict_decode_hot_slots_in_prefill();
    puts("expert host tier ok");
    return 0;
}
