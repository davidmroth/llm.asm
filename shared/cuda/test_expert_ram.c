/* Lock down RAM residency, heat ranking, TOCTOU safety, and miss order. */
#define _DEFAULT_SOURCE
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "ram_decode_prep.h"
#include "ram_readahead.h"

enum { LAYERS = 2, EXPERTS = 160, BUNDLE = 8192, TILES = EXPERTS };
static uint64_t available_bytes = 16ULL << 30;

uint64_t __wrap_sys_mem_available(void) {
    return available_bytes;
}

typedef struct { uint32_t expert, start, end, reserved; } Tile;
typedef struct { uint32_t count, padding[3]; Tile tiles[TILES]; } Tasks;

extern void expert_ram_init(void);
extern void expert_ram_begin_prefill(void);
extern void expert_ram_begin_decode(void);
extern void expert_ram_prefetch_layer(void *layer, unsigned index);
extern void expert_ram_note_prefill(void);
extern void expert_ram_note_decode(unsigned layer, const uint32_t *ids, unsigned topk);
extern void expert_ram_touch_prefill(void);
extern void expert_ram_prefer_ram(void);
extern int expert_ram_bundle_in_ram(const void *bundle);
extern uint32_t expert_ram_heat_of(unsigned layer, unsigned expert);
extern void expert_ram_prefetch_ahead(unsigned layer);
extern void expert_ram_submit_decode_prep(unsigned layer);
extern void expert_ram_wait_decode_prep(unsigned layer);
extern uint32_t g_ram_decay_interval;
extern uint32_t g_ram_prefetch_cap;
extern uint32_t g_ram_lookahead;
extern uint32_t g_ram_heat_min;
extern uint64_t g_expert_ram_prefetches;
extern uint64_t g_ram_prefill_prefetches;
extern uint64_t g_ram_decode_prefetches;
extern uint64_t g_ram_prefetch_hits;
extern uint64_t g_ram_prefetch_wasted;

extern int __real_sys_mincore(void *addr, uint64_t length, unsigned char *vec);
extern int __real_sys_madvise(void *addr, uint64_t length, int advice);

static int g_wrap_mincore;
static int g_wrap_flip;
static uint64_t g_wrap_calls;

static pthread_mutex_t g_block_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_block_cv = PTHREAD_COND_INITIALIZER;
static int g_block_mincore;
static int g_mincore_entered;

static int g_record_madvise;
static uint64_t g_madv_calls;
static uint64_t g_madv_total_bytes;
static uint64_t g_madv_max_chunk;
static uintptr_t g_madv_expected_next;
static int g_madv_contiguous;

/* Trap unless every caller honors the 16-byte stack alignment C requires. */
__asm__(".text\n"
        ".globl __wrap_ram_readahead_submit\n"
        "__wrap_ram_readahead_submit:\n"
        "lea 8(%rsp), %rax\n"
        "test $15, %al\n"
        "jz __real_ram_readahead_submit\n"
        "ud2\n");

int __wrap_sys_madvise(void *addr, uint64_t length, int advice) {
    if (g_record_madvise && advice == MADV_WILLNEED) {
        if (g_madv_calls == 0) {
            g_madv_expected_next = (uintptr_t)addr + length;
            g_madv_contiguous = 1;
        } else if ((uintptr_t)addr != g_madv_expected_next) {
            g_madv_contiguous = 0;
        } else {
            g_madv_expected_next += length;
        }
        g_madv_calls++;
        g_madv_total_bytes += length;
        if (length > g_madv_max_chunk) {
            g_madv_max_chunk = length;
        }
        return 0;
    }
    return __real_sys_madvise(addr, length, advice);
}

int __wrap_sys_mincore(void *addr, uint64_t length, unsigned char *vec) {
    g_wrap_calls++;
    pthread_mutex_lock(&g_block_lock);
    if (g_block_mincore) {
        g_mincore_entered = 1;
        pthread_cond_broadcast(&g_block_cv);
        while (g_block_mincore)
            pthread_cond_wait(&g_block_cv, &g_block_lock);
    }
    pthread_mutex_unlock(&g_block_lock);
    if (!g_wrap_mincore)
        return __real_sys_mincore(addr, length, vec);
    size_t pages = length / 4096;
    unsigned char resident = (unsigned char)(g_wrap_flip & 1);
    g_wrap_flip++;
    memset(vec, resident, pages);
    return 0;
}

uint32_t g_expert_cache_mode = 1;
uint8_t *g_exp_host_base;
uint64_t g_exp_bundle_bytes = BUNDLE;
uint32_t g_cfg_nlayers = LAYERS, g_cfg_nexp = EXPERTS;
uint8_t *g_exp_dma_base;
uint32_t g_pf_wave_total, g_pf_cur_layer;
int32_t *g_exp_key_to_slot;

static void reset_vram_map(void) {
    for (unsigned i = 0; i < LAYERS * EXPERTS; ++i)
        g_exp_key_to_slot[i] = -1;
}

static uint8_t *bundle_at(unsigned layer, unsigned expert) {
    return g_exp_host_base + ((layer * EXPERTS) + expert) * BUNDLE;
}

static void drop_bundle(unsigned layer, unsigned expert) {
    uint8_t *bundle = bundle_at(layer, expert);
    ram_resident_forget(bundle);
    assert(madvise(bundle, BUNDLE, MADV_DONTNEED) == 0);
}

static void fill_bundle(unsigned layer, unsigned expert) {
    memset(bundle_at(layer, expert), (int)(expert + 1), BUNDLE);
}

static void write_tasks(const uint32_t *experts, unsigned count) {
    Tasks *tasks = (Tasks *)(g_exp_dma_base + 4096);
    tasks->count = count;
    for (unsigned i = 0; i < count; ++i)
        tasks->tiles[i] = (Tile){experts[i], i, i + 1, 0};
    g_pf_wave_total = count;
}

static uint32_t task_expert(unsigned index) {
    Tasks *tasks = (Tasks *)(g_exp_dma_base + 4096);
    return tasks->tiles[index].expert;
}

static void test_dropped_pages_leave_ram(void) {
    reset_vram_map();
    fill_bundle(0, 1);
    assert(expert_ram_bundle_in_ram(bundle_at(0, 1)) == 1);
    drop_bundle(0, 1);
    assert(expert_ram_bundle_in_ram(bundle_at(0, 1)) == 0);
}

static void test_touch_prefetches_ssd_misses(void) {
    uint32_t experts[] = {2, 3};
    reset_vram_map();
    fill_bundle(0, 2);
    fill_bundle(0, 3);
    drop_bundle(0, 2);
    drop_bundle(0, 3);
    write_tasks(experts, 2);
    g_pf_cur_layer = 0;
    uint64_t before = g_expert_ram_prefetches;
    expert_ram_touch_prefill();
    assert(g_expert_ram_prefetches == before + 2);
}

static void test_touch_skips_vram_resident_experts(void) {
    uint32_t experts[] = {2, 3};
    reset_vram_map();
    g_exp_key_to_slot[0 * EXPERTS + 2] = 0;
    fill_bundle(0, 2);
    fill_bundle(0, 3);
    drop_bundle(0, 2);
    drop_bundle(0, 3);
    write_tasks(experts, 2);
    g_pf_cur_layer = 0;
    uint64_t before = g_expert_ram_prefetches;
    expert_ram_touch_prefill();
    assert(g_expert_ram_prefetches == before + 1);
}

static void test_touch_deduplicates_tiles_of_same_expert(void) {
    uint32_t experts[] = {2, 2, 2, 3};
    reset_vram_map();
    fill_bundle(0, 2);
    fill_bundle(0, 3);
    drop_bundle(0, 2);
    drop_bundle(0, 3);
    write_tasks(experts, 4);
    g_pf_cur_layer = 0;
    uint64_t before = g_expert_ram_prefetches;
    expert_ram_touch_prefill();
    assert(g_expert_ram_prefetches == before + 2);
}

static void test_heat_prefetch_skips_cold_start(void) {
    reset_vram_map();
    uint64_t before = g_expert_ram_prefetches;
    expert_ram_prefetch_layer(NULL, 1);
    assert(g_expert_ram_prefetches == before);
}

static void test_heat_prefetch_reads_likely_non_vram_experts(void) {
    uint32_t experts[] = {4, 4, 5};
    reset_vram_map();
    g_exp_key_to_slot[1 * EXPERTS + 4] = 0;
    fill_bundle(1, 4);
    fill_bundle(1, 5);
    write_tasks(experts, 3);
    g_pf_cur_layer = 1;
    expert_ram_note_prefill();
    drop_bundle(1, 4);
    drop_bundle(1, 5);
    uint64_t before = g_expert_ram_prefetches;
    expert_ram_prefetch_layer(NULL, 1);
    assert(g_expert_ram_prefetches == before + 1);
}

static void test_prefer_ram_orders_resident_misses_first(void) {
    uint32_t experts[] = {0, 1, 6};
    reset_vram_map();
    fill_bundle(0, 0);
    fill_bundle(0, 1);
    fill_bundle(0, 6);
    drop_bundle(0, 0);
    drop_bundle(0, 6);
    write_tasks(experts, 3);
    g_pf_cur_layer = 0;
    expert_ram_prefer_ram();
    assert(task_expert(0) == 1);
    assert(task_expert(1) == 0 || task_expert(1) == 6);
    assert(task_expert(2) == 0 || task_expert(2) == 6);
    assert(task_expert(1) != task_expert(2));
}

static void test_prefer_ram_probes_each_expert_once_under_flipping_mincore(void) {
    uint32_t experts[] = {0, 0, 1, 1, 6, 7};
    unsigned seen[EXPERTS] = {0};
    reset_vram_map();
    write_tasks(experts, 6);
    g_pf_cur_layer = 0;
    g_wrap_mincore = 1;
    g_wrap_flip = 0;
    g_wrap_calls = 0;
    expert_ram_prefer_ram();
    g_wrap_mincore = 0;
    assert(g_wrap_calls == 4);
    for (unsigned i = 0; i < 6; ++i)
        seen[task_expert(i)]++;
    assert(seen[0] == 2 && seen[1] == 2 && seen[6] == 1 && seen[7] == 1);
    /* Duplicate tiles of the same expert must remain adjacent. */
    for (unsigned i = 0; i < 5; ++i) {
        uint32_t cur = task_expert(i);
        if (cur == 0 || cur == 1) {
            if (seen[cur] == 2) {
                assert(task_expert(i + 1) == cur);
                seen[cur] = 0;
            }
        }
    }
}

static void test_decode_heat_survives_across_cold_tokens(void) {
    uint32_t hot[] = {2};
    uint32_t cold[] = {3};
    g_ram_decay_interval = 16;
    expert_ram_note_decode(0, hot, 1);
    expert_ram_note_decode(0, hot, 1);
    assert(expert_ram_heat_of(0, 2) == 2);
    for (unsigned i = 0; i < 6; ++i)
        expert_ram_note_decode(0, cold, 1);
    assert(expert_ram_heat_of(0, 2) == 2);
    assert(expert_ram_heat_of(0, 3) == 6);
}

static void test_heat_decays_at_interval_boundary_only(void) {
    uint32_t hot[] = {0};
    uint32_t other[] = {1};
    /* Flush any prior age on layer 1 (from earlier tests) so age starts at 0. */
    g_ram_decay_interval = 1;
    expert_ram_note_decode(1, other, 1);
    uint32_t before_hot = expert_ram_heat_of(1, 0);
    g_ram_decay_interval = 4;
    expert_ram_note_decode(1, hot, 1);
    assert(expert_ram_heat_of(1, 0) == before_hot + 1);
    expert_ram_note_decode(1, other, 1);
    expert_ram_note_decode(1, other, 1);
    assert(expert_ram_heat_of(1, 0) == before_hot + 1);
    /* 4th note on layer 1 halves prior heat before adding this note's count. */
    uint32_t expected_after = (before_hot + 1) >> 1;
    expert_ram_note_decode(1, other, 1);
    assert(expert_ram_heat_of(1, 0) == expected_after);
}

static void test_heat_decay_is_isolated_per_layer(void) {
    uint32_t id[] = {7};
    g_ram_decay_interval = 2;
    expert_ram_note_decode(0, id, 1);
    expert_ram_note_decode(1, id, 1);
    uint32_t l0_before = expert_ram_heat_of(0, 7);
    uint32_t l1_before = expert_ram_heat_of(1, 7);
    /* Trigger multiple decays on layer 0 only; layer 1 must stay untouched. */
    uint32_t other[] = {6};
    for (unsigned i = 0; i < 6; ++i)
        expert_ram_note_decode(0, other, 1);
    assert(expert_ram_heat_of(0, 7) < l0_before);
    assert(expert_ram_heat_of(1, 7) == l1_before);
}

static void test_heat_out_of_bounds_returns_zero(void) {
    assert(expert_ram_heat_of(LAYERS, 0) == 0);
    assert(expert_ram_heat_of(0, EXPERTS) == 0);
}

static void prepare_cold_routes(void) {
    uint32_t ids[EXPERTS];
    g_pf_cur_layer = 0;
    reset_vram_map();
    for (unsigned i = 0; i < EXPERTS; ++i) {
        ids[i] = i;
        fill_bundle(0, i);
        drop_bundle(0, i);
    }
    write_tasks(ids, EXPERTS);
}

static void test_confirmed_routes_prefetch_every_miss_within_reserve(void) {
    prepare_cold_routes();
    uint64_t before = g_expert_ram_prefetches;
    expert_ram_touch_prefill();
    assert(g_expert_ram_prefetches - before == EXPERTS);
}

static void test_predictions_keep_the_smaller_budget(void) {
    prepare_cold_routes();
    expert_ram_note_prefill();
    uint64_t before = g_expert_ram_prefetches;
    expert_ram_prefetch_layer(NULL, 0);
    assert(g_expert_ram_prefetches - before == 64);
}

static void prepare_layer1_heat(void) {
    uint32_t experts[] = {4, 4, 5};
    reset_vram_map();
    fill_bundle(1, 4);
    fill_bundle(1, 5);
    write_tasks(experts, 3);
    g_pf_cur_layer = 1;
    expert_ram_note_prefill();
    drop_bundle(1, 4);
    drop_bundle(1, 5);
}

static void test_decode_prefetch_counts_separately_from_prefill(void) {
    prepare_layer1_heat();
    expert_ram_begin_prefill();
    uint64_t prefill_before = g_ram_prefill_prefetches;
    uint64_t decode_before = g_ram_decode_prefetches;
    expert_ram_prefetch_layer(NULL, 1);
    assert(g_ram_prefill_prefetches > prefill_before);
    assert(g_ram_decode_prefetches == decode_before);
}

static void test_prefetch_cap_limits_decode_guesses(void) {
    prepare_layer1_heat();
    expert_ram_begin_decode();
    g_ram_prefetch_cap = 1;
    uint64_t before = g_ram_decode_prefetches;
    expert_ram_prefetch_layer(NULL, 1);
    assert(g_ram_decode_prefetches - before == 1);
    g_ram_prefetch_cap = 64;
}

static void test_heat_min_skips_lukewarm_experts(void) {
    uint32_t once[] = {7};
    reset_vram_map();
    fill_bundle(1, 7);
    expert_ram_note_decode(1, once, 1);
    drop_bundle(1, 7);
    expert_ram_begin_decode();
    g_ram_heat_min = 1000000;
    uint64_t before = g_ram_decode_prefetches;
    expert_ram_prefetch_layer(NULL, 1);
    assert(g_ram_decode_prefetches == before);
    g_ram_heat_min = 1;
    expert_ram_prefetch_layer(NULL, 1);
    assert(g_ram_decode_prefetches > before);
}

static void test_lookahead_prefetches_the_next_layer(void) {
    prepare_layer1_heat();
    expert_ram_begin_decode();
    g_ram_lookahead = 1;
    uint64_t before = g_ram_decode_prefetches;
    expert_ram_prefetch_ahead(0);
    assert(g_ram_decode_prefetches > before);
}

static void test_decode_prefetch_hit_and_waste_are_scored(void) {
    uint32_t routed[] = {4};
    uint32_t unused[] = {9};
    prepare_layer1_heat();
    expert_ram_begin_decode();
    uint64_t hits_before = g_ram_prefetch_hits;
    uint64_t wasted_before = g_ram_prefetch_wasted;
    uint64_t decode_before = g_ram_decode_prefetches;
    expert_ram_prefetch_layer(NULL, 1);
    assert(g_ram_decode_prefetches > decode_before);
    expert_ram_note_decode(1, routed, 1);
    assert(g_ram_prefetch_hits > hits_before);
    drop_bundle(1, 4);
    drop_bundle(1, 5);
    expert_ram_prefetch_layer(NULL, 1);
    expert_ram_note_decode(1, unused, 1);
    assert(g_ram_prefetch_wasted > wasted_before);
}

static void wait_for_blocked_mincore(void) {
    pthread_mutex_lock(&g_block_lock);
    while (!g_mincore_entered)
        pthread_cond_wait(&g_block_cv, &g_block_lock);
    pthread_mutex_unlock(&g_block_lock);
}

static void unblock_mincore(void) {
    pthread_mutex_lock(&g_block_lock);
    g_block_mincore = 0;
    pthread_cond_broadcast(&g_block_cv);
    pthread_mutex_unlock(&g_block_lock);
}

static void test_decode_submit_returns_before_prep_finishes(void) {
    prepare_layer1_heat();
    expert_ram_begin_decode();
    pthread_mutex_lock(&g_block_lock);
    g_block_mincore = 1;
    g_mincore_entered = 0;
    pthread_mutex_unlock(&g_block_lock);
    uint64_t before = g_ram_decode_prefetches;
    expert_ram_submit_decode_prep(1);
    wait_for_blocked_mincore();
    assert(g_ram_decode_prefetches == before);
    unblock_mincore();
    expert_ram_wait_decode_prep(1);
    ram_decode_prep_drain();
    assert(g_ram_decode_prefetches > before);
}

static void test_decode_submit_prepares_each_layer_once(void) {
    prepare_layer1_heat();
    expert_ram_begin_decode();
    g_ram_lookahead = 1;
    uint64_t before = g_ram_decode_prefetches;
    expert_ram_submit_decode_prep(0);
    ram_decode_prep_drain();
    uint64_t after_first = g_ram_decode_prefetches;
    assert(after_first > before);
    expert_ram_submit_decode_prep(1);
    ram_decode_prep_drain();
    assert(g_ram_decode_prefetches == after_first);
}

static void test_resident_cache_skips_repeat_mincore(void) {
    prepare_layer1_heat();
    fill_bundle(1, 4);
    fill_bundle(1, 5);
    expert_ram_begin_decode();
    expert_ram_prefetch_layer(NULL, 1);
    uint64_t before = g_wrap_calls;
    expert_ram_prefetch_layer(NULL, 1);
    assert(g_wrap_calls == before);
}

static void test_wait_then_note_decode_scores_async_hits(void) {
    uint32_t routed[] = {4};
    prepare_layer1_heat();
    expert_ram_begin_decode();
    uint64_t hits_before = g_ram_prefetch_hits;
    expert_ram_submit_decode_prep(1);
    expert_ram_note_decode(1, routed, 1);
    assert(g_ram_prefetch_hits > hits_before);
}

static void test_willneed_chunks_large_bundles_at_128k(void) {
    const uint64_t big_bundle = 307200; /* 300 KiB = 128 KiB + 128 KiB + 44 KiB */
    uint8_t *big_slab = mmap(NULL, big_bundle * 2, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(big_slab != MAP_FAILED);

    uint8_t *saved_base = g_exp_host_base;
    uint64_t saved_bundle = g_exp_bundle_bytes;
    g_exp_host_base = big_slab;
    g_exp_bundle_bytes = big_bundle;

    reset_vram_map();
    uint32_t experts[] = {0};
    write_tasks(experts, 1);
    g_pf_cur_layer = 0;
    assert(madvise(big_slab, big_bundle, MADV_DONTNEED) == 0);

    ram_readahead_drain();
    g_record_madvise = 1;
    g_madv_calls = 0;
    g_madv_total_bytes = 0;
    g_madv_max_chunk = 0;
    g_madv_contiguous = 0;
    uint64_t pref_before = g_expert_ram_prefetches;

    expert_ram_touch_prefill();
    ram_readahead_drain();

    g_record_madvise = 0;
    assert(g_expert_ram_prefetches == pref_before + 1);
    assert(g_madv_calls == 3);
    assert(g_madv_total_bytes == big_bundle);
    assert(g_madv_max_chunk == 131072);
    assert(g_madv_contiguous == 1);

    /* Verify clean shutdown and lazy restart on subsequent submit. */
    ram_readahead_shutdown();
    g_record_madvise = 1;
    g_madv_calls = 0;
    g_madv_total_bytes = 0;
    g_madv_max_chunk = 0;
    g_madv_contiguous = 0;
    ram_readahead_submit(big_slab, big_bundle);
    ram_readahead_drain();
    g_record_madvise = 0;
    assert(g_madv_calls == 3);
    assert(g_madv_total_bytes == big_bundle);
    assert(g_madv_max_chunk == 131072);
    assert(g_madv_contiguous == 1);

    g_exp_host_base = saved_base;
    g_exp_bundle_bytes = saved_bundle;
    munmap(big_slab, big_bundle * 2);
}

static void test_pressure_only_allows_whole_bundles_above_reserve(void) {
    prepare_cold_routes();
    available_bytes = (8ULL << 30) + 3 * BUNDLE - 1;
    expert_ram_touch_prefill();
    assert(g_expert_ram_prefetches == 2);
    available_bytes = (8ULL << 30) - 1;
    expert_ram_touch_prefill();
    assert(g_expert_ram_prefetches == 2);
}

int main(int argc, char **argv) {
    size_t slab = (size_t)LAYERS * EXPERTS * BUNDLE;
    g_exp_host_base = mmap(NULL, slab, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    g_exp_dma_base = mmap(NULL, 1 << 20, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    g_exp_key_to_slot = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(g_exp_host_base != MAP_FAILED);
    assert(g_exp_dma_base != MAP_FAILED);
    assert(g_exp_key_to_slot != MAP_FAILED);
    expert_ram_init();
    if (argc == 2 && !strcmp(argv[1], "pressure")) {
        test_pressure_only_allows_whole_bundles_above_reserve();
        ram_decode_prep_shutdown();
        ram_readahead_shutdown();
        return 0;
    }
    test_dropped_pages_leave_ram();
    test_touch_prefetches_ssd_misses();
    test_touch_skips_vram_resident_experts();
    test_touch_deduplicates_tiles_of_same_expert();
    test_heat_prefetch_skips_cold_start();
    test_heat_prefetch_reads_likely_non_vram_experts();
    test_prefer_ram_orders_resident_misses_first();
    test_prefer_ram_probes_each_expert_once_under_flipping_mincore();
    test_decode_heat_survives_across_cold_tokens();
    test_heat_decays_at_interval_boundary_only();
    test_heat_decay_is_isolated_per_layer();
    test_heat_out_of_bounds_returns_zero();
    test_confirmed_routes_prefetch_every_miss_within_reserve();
    test_predictions_keep_the_smaller_budget();
    test_decode_prefetch_counts_separately_from_prefill();
    test_prefetch_cap_limits_decode_guesses();
    test_heat_min_skips_lukewarm_experts();
    test_lookahead_prefetches_the_next_layer();
    test_decode_prefetch_hit_and_waste_are_scored();
    test_decode_submit_returns_before_prep_finishes();
    test_decode_submit_prepares_each_layer_once();
    test_resident_cache_skips_repeat_mincore();
    test_wait_then_note_decode_scores_async_hits();
    test_willneed_chunks_large_bundles_at_128k();
    ram_decode_prep_shutdown();
    ram_readahead_shutdown();
    puts("expert ram prefetch ok");
    return 0;
}
