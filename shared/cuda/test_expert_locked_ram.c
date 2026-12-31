/* Lock down no-duplicate locked RAM, GPU residency skips, and admit/evict moves. */
#include "expert_locked_ram.h"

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
int32_t *g_exp_key_to_slot;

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
    if (!g_exp_key_to_slot) {
        g_exp_key_to_slot = malloc(KEYS * sizeof(int32_t));
        assert(g_exp_key_to_slot);
    }
    for (key = 0; key < KEYS; ++key) {
        memset(bundle_at(key), (int)(key + 1), BUNDLE);
        g_exp_key_to_slot[key] = -1;
    }
}

static void fresh_tier(void) {
    expert_locked_ram_reset();
    reset_source();
    g_available = (8ULL << 30) + (BUNDLE * 4);
    g_fail_pin = 0;
    expert_locked_ram_init();
}

static void test_disabled_when_reserve_cannot_hold_one_bundle(void) {
    expert_locked_ram_reset();
    reset_source();
    g_available = (8ULL << 30) + BUNDLE - 1;
    expert_locked_ram_init();
    assert(!expert_locked_ram_enabled());
    assert(expert_locked_ram_bind(bundle_at(0)) == NULL);
}

static void test_bind_pins_a_non_gpu_expert_once(void) {
    void *first;
    void *second;
    fresh_tier();
    assert(expert_locked_ram_enabled());
    first = expert_locked_ram_bind(bundle_at(3));
    second = expert_locked_ram_bind(bundle_at(3));
    assert(first);
    assert(first == second);
    assert(memcmp(first, bundle_at(3), BUNDLE) == 0);
    assert(expert_locked_ram_hits() >= 1);
}

static void test_gpu_resident_expert_is_not_duplicated(void) {
    fresh_tier();
    g_exp_key_to_slot[2] = 7;
    assert(expert_locked_ram_bind(bundle_at(2)) == NULL);
    assert(expert_locked_ram_fallbacks() >= 1);
}

static void test_admit_drops_the_locked_copy(void) {
    void *held;
    fresh_tier();
    held = expert_locked_ram_bind(bundle_at(1));
    assert(held);
    expert_locked_ram_note_gpu_admit(1);
    g_exp_key_to_slot[1] = 0;
    assert(expert_locked_ram_bind(bundle_at(1)) == NULL);
}

static void test_evict_returns_the_bundle_to_locked_ram(void) {
    void *held;
    fresh_tier();
    g_exp_key_to_slot[4] = 1;
    expert_locked_ram_note_gpu_evict(4, bundle_at(4));
    g_exp_key_to_slot[4] = -1;
    held = expert_locked_ram_bind(bundle_at(4));
    assert(held);
    assert(memcmp(held, bundle_at(4), BUNDLE) == 0);
}

static void test_full_tier_falls_back_instead_of_evicting(void) {
    fresh_tier();
    assert(expert_locked_ram_bind(bundle_at(0)));
    assert(expert_locked_ram_bind(bundle_at(1)));
    assert(expert_locked_ram_bind(bundle_at(2)));
    assert(expert_locked_ram_bind(bundle_at(3)));
    assert(expert_locked_ram_bind(bundle_at(4)) == NULL);
}

static void test_budget_never_exceeds_the_eight_gib_cap(void) {
    g_available = 40ULL << 30;
    assert(expert_locked_ram_budget_bytes() == (8ULL << 30));
    g_available = (8ULL << 30) + (BUNDLE * 4);
    assert(expert_locked_ram_budget_bytes() == (BUNDLE * 4));
}

int main(void) {
    test_disabled_when_reserve_cannot_hold_one_bundle();
    test_bind_pins_a_non_gpu_expert_once();
    test_gpu_resident_expert_is_not_duplicated();
    test_admit_drops_the_locked_copy();
    test_evict_returns_the_bundle_to_locked_ram();
    test_full_tier_falls_back_instead_of_evicting();
    test_budget_never_exceeds_the_eight_gib_cap();
    expert_locked_ram_reset();
    puts("expert locked ram ok");
    return 0;
}
