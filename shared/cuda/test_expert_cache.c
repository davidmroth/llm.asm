/* Exercise the real host cache with CPU memory standing in for CUDA buffers.
 * The model uses tiny weight rows but the Flash Next layer and routing shape. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    LAYERS = 24, EXPERTS = 512, TOP_K = 8, SLOTS = 7916,
    TOTAL_SLOTS = SLOTS + 32, HOT = (TOTAL_SLOTS - EXPERTS) / (LAYERS - 1),
    WIDTH = 32, BUNDLE = 3 * WIDTH * WIDTH / 32 * 18,
    HEADER = 256, HEADROOM = 256 * 1024 * 1024, PROMPT = 4096,
    VISION_PEAK = 1330 * 1024 * 1024, VISION_MARGIN = 256 * 1024 * 1024,
    VISION_HEADROOM = VISION_PEAK + VISION_MARGIN, SWAP_SLOTS = 32,
    EXTRA_PAIRS = (PROMPT * TOP_K - HOT * 96 - (EXPERTS - HOT) * 8) / 2
};
typedef struct { uint32_t expert, start, end, reserved; } Tile;
typedef struct { uint32_t count, padding[3]; Tile tiles[4095]; } Tasks;
typedef struct { uint8_t padding[208]; uint64_t offset; } Layer;

extern void expert_cache_init(void *);
extern void expert_cache_begin_layer_pair(unsigned device);
extern void expert_cache_end_layer_pair(void);
extern unsigned expert_cache_begin_prefill(const Layer *, unsigned);
extern void expert_cache_prefer_resident(void);
extern unsigned expert_cache_next_prefill_wave(void);
extern void expert_cache_arm_overlap(void);
extern uint32_t *expert_cache_prepare_decode(const Layer *, unsigned);
extern uint32_t *expert_cache_prepare_host_ids(const Layer *, unsigned, const uint32_t *, unsigned);
extern uint64_t g_expert_cache_misses;
extern uint64_t g_expert_cache_evictions;
extern uint64_t g_local_slots;
extern uint32_t g_exp_evict_policy;
extern uint32_t expert_cache_evictions_of(uint32_t key);
extern uint32_t expert_cache_freq_of(uint32_t key);
extern void expert_cache_reset_stats(void);
extern uint64_t g_expert_cache_budget_mb;
extern uint8_t *g_exp_dma_base;
extern uint64_t g_exp_bundle_bytes;
extern uint32_t pf_installed;
extern void expert_cpu_submit(void);
extern void expert_cpu_finish(void);
extern int expert_cpu_enabled(void);
extern uint32_t g_pf_wave_total;
extern void *g_exp_tbl_event[2];
extern uint32_t g_exp_local_layers;
extern uint8_t g_exp_per_layer;
extern uint32_t g_exp_gpu_keep;
extern uint32_t *g_ram_heat;
extern uint8_t g_ram_ready;
extern int32_t *g_exp_key_to_slot;
extern void expert_cache_preload_hot(void);
uint8_t *g_layer_descs;
static uint8_t layer_descs[LAYERS * 288];
extern void expert_cache_arm_pair_layers(void);
extern unsigned expert_cache_layer_bucket(unsigned layer);
extern const Layer *g_pf_cur_ld;
extern uint32_t g_pf_cur_layer;

/* Link the same model configuration and transfer ABI used by the worker. */
uint32_t g_cfg_nlayers = 2 * LAYERS, g_cfg_nexp = EXPERTS, g_cfg_topk = TOP_K;
uint32_t g_cfg_hidden = WIDTH, g_cfg_moe_inter = WIDTH, g_cfg_flags = 1, g_pf_B, g_pf_start_pos;
uint8_t g_dual_gpu = 1;
uint64_t g_model_size;
void *g_d_slab, *g_stream, *g_d_pf_h, *g_d_pf_ple_emb;
void *g_d_pf_moe_sorted_w, *g_d_pf_moe_tok_idx, *g_d_pf_qkv, *g_d_pf_router, *g_d_pf_x;
static Tasks tasks;
static uint32_t routed[TOP_K];
Tasks *g_d_pf_moe_tasks = &tasks;
uint32_t *g_d_exp_ids = routed;
static uint32_t *gate_weights;
static uint64_t calibration_ns = 1000000;
static unsigned copy_stream, event_count, joins, ring_waits, tbl_waits, split_launches;
static unsigned copy_records, stream_syncs_in_layer;
static unsigned events[20];
static unsigned event_kind[20]; /* 0=unused/legacy, 1=copy_bank0, 2=copy_bank1, 3=tbl_bank0, 4=tbl_bank1 */
static const void *resident_table;
static unsigned planes;
static const uint8_t *sources[16];
static unsigned issued;
static unsigned bank_in_flight[2];
static unsigned bank_recorded[2];
static unsigned bank_issued[2];
static const void *bank_tbl_src[2];
static unsigned bank_tbl_in_flight[2];
static unsigned next_copy_ev;
static unsigned next_tbl_ev;
static unsigned stream_test_active;
static unsigned overlap_test_active;
#ifdef HOST_TIER
extern unsigned char g_exp_overlap_bank;
extern unsigned char stream_active_bank;
static unsigned host_tier_issued[2];
#endif
static unsigned prev_stream_syncs;
static unsigned copy_stream_syncs;
static unsigned overlap_copy_waits;
static unsigned overlap_tbl_waits;
static unsigned overlap_tbl_records;
static unsigned overlap_last_bank;
static unsigned *overlap_copy_ev[2];
static const void *overlap_tbl_src[2];
static unsigned overlap_tbl_seq[2];
static unsigned overlap_tbl_last_bank;
static unsigned overlap_wave_banks_seen;

/* Only the clock is simulated: run the actual calibration, not a test flag. */
uint64_t __wrap_sys_clock_ns(void) {
    static uint64_t now;
    return now += calibration_ns;
}

static int gpu1_gets_vision_room = 1;
extern uint64_t g_expert_cache_slots;
extern uint8_t g_vision_dynamic;
uint64_t cuda_free_bytes(void) {
    uint64_t free_bytes = (uint64_t)HEADROOM + (uint64_t)SLOTS * BUNDLE;
    /* The second init is GPU 1. Existing dual-card fixtures keep the same
     * slot count by giving that card the extra vision reserve. */
    if (!g_vision_dynamic && gpu1_gets_vision_room && g_expert_cache_slots)
        free_bytes += (uint64_t)VISION_HEADROOM - HEADROOM + (uint64_t)SWAP_SLOTS * BUNDLE;
    return free_bytes;
}
void *cuda_alloc(size_t bytes) {
    void *buffer = calloc(1, bytes);
    assert(buffer);
    if (!gate_weights) gate_weights = buffer;
    return buffer;
}
void cuda_dtoh_async(void *dst, const void *src, size_t bytes, void *stream) {
    (void)stream;
    memcpy(dst, src, bytes);
}
int cuMemcpyDtoDAsync_v2(void *dst, const void *src, size_t bytes, void *stream) {
    (void)stream;
    memcpy(dst, src, bytes);
    return 0;
}
int cuMemcpyPeerAsync(void *dst, void *dst_ctx, const void *src, void *src_ctx,
                      size_t bytes, void *stream) {
    (void)dst_ctx;
    (void)src_ctx;
    (void)stream;
    memcpy(dst, src, bytes);
    return 0;
}
unsigned char peer_rt[192];
unsigned char g_engine_rt[192];
static const uint8_t *ring_base;

void cuda_htod_async(void *dst, const void *src, size_t bytes, void *stream) {
    if (stream == &copy_stream) {
        if (planes++ % 4 == 0) {
            const uint8_t *p = src;
            /* Derive the exact DMA ring slot from the host staging address. */
            if (!ring_base) {
                ring_base = g_exp_dma_base + 4096 + 65536 + 65536 + 65536;
            }
#ifdef HOST_TIER
            /* Direct DMA from the pinned host tier skips the staging ring. */
            if (p < ring_base || p >= ring_base + 16 * BUNDLE) {
                unsigned bank = (overlap_test_active ? g_exp_overlap_bank
                                                    : stream_active_bank) & 1u;
                bank_in_flight[bank] = 1;
                ++bank_issued[bank];
                ++host_tier_issued[bank];
                overlap_last_bank = bank;
                ++issued;
            } else
#endif
            {
            assert(p >= ring_base);
            unsigned slot = (unsigned)((size_t)(p - ring_base) / BUNDLE);
            assert(slot < 16);
            if (sources[slot]) {
                fprintf(stderr, "ERROR: ring slot %u overwritten while in flight\n", slot);
                abort();
            }
            sources[slot] = p;
            unsigned bank = slot / 8;
            bank_in_flight[bank] = 1;
            ++bank_issued[bank];
            overlap_last_bank = bank;
            ++issued;
            }
        }
    }
    if (dst == &tasks) {
        if (overlap_test_active) {
            if (overlap_tbl_src[0] == src || overlap_tbl_src[1] == src) {
                fprintf(stderr, "ERROR: overlap task table buffer reused while in flight\n");
                abort();
            }
            unsigned tbl_bank = (src == g_exp_dma_base + 4096 + 65536) ? 0u : 1u;
            overlap_tbl_src[tbl_bank] = src;
            overlap_tbl_last_bank = tbl_bank;
            overlap_wave_banks_seen |= (1u << tbl_bank);
            ++overlap_tbl_seq[tbl_bank];
        } else if (stream_test_active) {
            /* Task table buffer must alternate while the previous table is in flight. */
            if (resident_table == src) {
                fprintf(stderr, "ERROR: task table buffer reused while in flight\n");
                abort();
            }
        }
        resident_table = src;
    }
    cuda_dtoh_async(dst, src, bytes, stream);
}
void cuda_host_register(void) {}
void cuda_host_unregister(void) {}
void cuda_free(void *ptr) { free(ptr); }
void cuda_sync(void) {}
extern void swap_expert_cache(void);
extern void vision_cache_bind(void *model);
extern int vision_cache_park_gpu1(void);
extern int vision_cache_restore_gpu1(void);
extern int vision_cache_is_parked(void);
static int cache_on_peer;
void switch_device(void *runtime) {
    int want_peer = runtime == peer_rt;
    if (want_peer != cache_on_peer) {
        swap_expert_cache();
        cache_on_peer = want_peer;
    }
}
void cuda_stream_sync(void *stream) {
    /* The miss-overlap path waits for the copy stream before filling a bank.
     * That wait does not retire the compute stream's task-table copy. */
    if (stream == &copy_stream) {
        ++copy_stream_syncs;
        memset(sources, 0, sizeof(sources));
        bank_in_flight[0] = bank_in_flight[1] = 0;
        issued = planes = 0;
        return;
    }
    resident_table = NULL;
    memset(sources, 0, sizeof(sources));
    bank_in_flight[0] = bank_in_flight[1] = 0;
    bank_recorded[0] = bank_recorded[1] = 0;
    bank_issued[0] = bank_issued[1] = 0;
#ifdef HOST_TIER
    host_tier_issued[0] = host_tier_issued[1] = 0;
#endif
    bank_tbl_in_flight[0] = bank_tbl_in_flight[1] = 0;
    bank_tbl_src[0] = bank_tbl_src[1] = NULL;
    issued = planes = 0;
    ++stream_syncs_in_layer;
}
void swap_device(void) { abort(); }
void switch_context(void) { abort(); }
void *cuda_host_alloc(size_t bytes) {
    void *chunk = calloc(1, bytes);
    assert(chunk);
    return chunk;
}
void cuda_htod(void *dst, const void *src, size_t bytes) {
    memcpy(dst, src, bytes);
}
void cuda_dtoh(void *dst, const void *src, size_t bytes) {
    memcpy(dst, src, bytes);
}
void *cuda_stream_create(void) { return &copy_stream; }
void cuda_check_or_die(int code) { assert(code == 0); }
int cuEventElapsedTime(float *ms, void *first, void *last) {
    (void)ms; (void)first; (void)last;
    abort(); /* Unnegotiated clients must not issue timing events. */
}
int cuEventCreate(unsigned **event, unsigned flags) {
    assert(flags == 2 && event_count < 20);
    unsigned idx = event_count++;
    if (idx >= 4 && idx < 6) {
        event_kind[idx] = 1 + (next_copy_ev++); /* 1=copy_b0, 2=copy_b1 */
    } else if (idx >= 6 && idx < 8) {
        event_kind[idx] = 3 + (next_tbl_ev++);  /* 3=tbl_b0, 4=tbl_b1 */
    }
    *event = &events[idx];
    return 0;
}
int cuEventRecord(unsigned *event, void *stream) {
    unsigned idx = (unsigned)(event - events);
    unsigned kind = event_kind[idx];
    if (overlap_test_active) {
        *event = 1;
        if (stream == &copy_stream) {
            assert(bank_issued[overlap_last_bank] > 0);
#ifdef HOST_TIER
            assert(host_tier_issued[overlap_last_bank] > 0
                || bank_issued[overlap_last_bank] <= 8);
#else
            assert(bank_issued[overlap_last_bank] <= 8);
#endif
            overlap_copy_ev[overlap_last_bank] = event;
            bank_recorded[overlap_last_bank] = 1;
            bank_issued[overlap_last_bank] = 0;
#ifdef HOST_TIER
            host_tier_issued[overlap_last_bank] = 0;
#endif
            ++copy_records;
        } else if ((void *)event == g_exp_tbl_event[0] || (void *)event == g_exp_tbl_event[1]) {
            unsigned b = ((void *)event == g_exp_tbl_event[0]) ? 0u : 1u;
            assert(b == overlap_tbl_last_bank);
            ++overlap_tbl_records;
        }
        return 0;
    }
    if (kind == 1 || kind == 2) {
        unsigned bank = kind - 1;
        assert(stream == &copy_stream);
        assert(planes == issued * 4);
        assert(bank_issued[bank] > 0);
#ifdef HOST_TIER
        assert(host_tier_issued[bank] > 0 || bank_issued[bank] <= 8);
#else
        assert(bank_issued[bank] <= 8);
#endif
        *event = issued;
        bank_recorded[bank] = 1;
        ++copy_records;
        return 0;
    }
    if (kind == 3 || kind == 4) {
        unsigned bank = kind - 3;
        assert(stream == g_stream);
        bank_tbl_src[bank] = resident_table;
        bank_tbl_in_flight[bank] = 1;
        *event = 1;
        return 0;
    }
    assert(stream == &copy_stream && planes == issued * 4);
    *event = issued;
    return 0;
}
int cuEventSynchronize(unsigned *event) {
    unsigned idx = (unsigned)(event - events);
    unsigned kind = event_kind[idx];
    if (overlap_test_active) {
        for (unsigned b = 0; b < 2; ++b) {
            if ((void *)event == g_exp_tbl_event[b]) {
                overlap_tbl_src[b] = NULL;
                if (resident_table == NULL || b == overlap_tbl_last_bank) {
                    resident_table = NULL;
                }
                ++overlap_tbl_waits;
                return 0;
            }
            if (event == overlap_copy_ev[b]) {
                for (unsigned i = b * 8; i < b * 8 + 8; ++i) sources[i] = NULL;
                bank_in_flight[b] = 0;
                bank_recorded[b] = 0;
                bank_issued[b] = 0;
#ifdef HOST_TIER
                host_tier_issued[b] = 0;
#endif
                overlap_copy_ev[b] = NULL;
                ++overlap_copy_waits;
                if (!bank_in_flight[0] && !bank_in_flight[1]) {
                    issued = planes = 0;
                }
                return 0;
            }
        }
        return 0;
    }
    if (kind == 1 || kind == 2) {
        unsigned bank = kind - 1;
        assert(bank_recorded[bank]);
        for (unsigned i = bank * 8; i < bank * 8 + 8; ++i) sources[i] = NULL;
        bank_in_flight[bank] = 0;
        bank_recorded[bank] = 0;
        bank_issued[bank] = 0;
#ifdef HOST_TIER
        host_tier_issued[bank] = 0;
#endif
        ++ring_waits;
        if (!bank_in_flight[0] && !bank_in_flight[1]) {
            issued = planes = 0;
        }
        return 0;
    }
    if (kind == 3 || kind == 4) {
        unsigned bank = kind - 3;
        assert(bank_tbl_in_flight[bank]);
        bank_tbl_in_flight[bank] = 0;
        if (resident_table == bank_tbl_src[bank]) resident_table = NULL;
        ++tbl_waits;
        return 0;
    }
    assert(issued >= 16 && *event == issued - 15);
    sources[issued % 16] = NULL;
    ++ring_waits;
    return 0;
}
int cuStreamWaitEvent(void *stream, unsigned *event, unsigned flags) {
    unsigned idx = (unsigned)(event - events);
    unsigned kind = event_kind[idx];
    if (overlap_test_active) {
        assert(stream == g_stream && !flags);
        ++joins;
        return 0;
    }
    assert(stream == g_stream && !flags && issued && *event == issued);
    if (kind == 1 || kind == 2) {
        unsigned bank = kind - 1;
        assert(bank_recorded[bank]);
        assert(bank_in_flight[bank]);
        /* WaitEvent orders g_stream behind copy_ev[bank]; DMA sources stay
         * reserved in sources[] until the CPU synchronizes copy_ev[bank]. */
        ++joins;
        return 0;
    }
    memset(sources, 0, sizeof(sources));
    issued = planes = 0;
    ++joins;
    return 0;
}

static void init_model(void) {
    uint8_t *model = calloc(1, HEADER + LAYERS * EXPERTS * BUNDLE);
    assert(model);
    /* Fields from model_format.inc: flags, expert slab offset, bundle bytes. */
    memcpy(model + 108, &g_cfg_flags, 4);
    memcpy(model + 216, &(uint64_t){HEADER}, 8);
    memcpy(model + 232, &(uint64_t){BUNDLE}, 8);
    for (uint32_t key = 0; key < LAYERS * EXPERTS; ++key)
        memcpy(model + HEADER + key * BUNDLE, &key, 4);
    for (uint32_t layer = 0; layer < LAYERS; ++layer) {
        uint64_t offset = layer * EXPERTS * BUNDLE;
        memcpy(layer_descs + layer * 288 + 208, &offset, sizeof(offset));
    }
    g_layer_descs = layer_descs;
    /* A second init keeps the live heat table. Clear it so each fixture
     * starts with an empty cache unless the test records usage itself. */
    if (g_ram_ready && g_ram_heat)
        memset(g_ram_heat, 0, (size_t)g_cfg_nlayers * EXPERTS * sizeof(uint32_t));
    expert_cache_init(model);
}

static uint32_t slot_key(uint32_t slot) {
    assert(slot < TOTAL_SLOTS);
    return gate_weights[slot * WIDTH * WIDTH / sizeof(uint32_t)];
}

/* Like moe_bucket_tokens, each tile carries the end of the entire group. */
static void make_tiles(unsigned hot_start, unsigned windows) {
    unsigned start = 0;
    tasks.count = 0;
    for (unsigned id = 0; id < EXPERTS; ++id) {
        unsigned rank = (id + EXPERTS - hot_start) % EXPERTS;
        unsigned count = rank < HOT ? 96 : (rank < HOT + EXTRA_PAIRS ? 10 : 8);
        unsigned end = start + count / windows;
        for (unsigned pos = start; pos < end; pos += 32)
            tasks.tiles[tasks.count++] = (Tile){id, pos, end, 0};
        start = end;
    }
    g_pf_B = PROMPT / windows;
    assert(start == g_pf_B * TOP_K);
}

static void run_layer(unsigned layer) {
    Layer desc = {.offset = layer * EXPERTS * BUNDLE};
    unsigned count = tasks.count;
    uint32_t expected[PROMPT * TOP_K];
    memset(expected, 0xff, sizeof(expected));
    for (unsigned i = 0; i < count; ++i)
        expected[tasks.tiles[i].start] = layer * EXPERTS + tasks.tiles[i].expert;
    assert(expert_cache_begin_prefill(&desc, layer) == count);
    expert_cpu_submit();
    expert_cache_prefer_resident();
    unsigned tiles, processed = 0;
    while ((tiles = expert_cache_next_prefill_wave())) {
        assert(tiles == tasks.count && processed + tiles <= count);
        if (processed) ++split_launches;
        processed += tiles;
        for (unsigned i = 0; i < tiles; ++i) {
            Tile tile = tasks.tiles[i];
            assert(tile.start < g_pf_B * TOP_K);
            assert(slot_key(tile.expert) == expected[tile.start]);
            expected[tile.start] = UINT32_MAX;
        }
    }
    assert(processed == count);
    if (!stream_test_active) {
        /* Every pending DMA copy must be joined onto g_stream (not dangling). */
        assert(!bank_in_flight[0] || bank_recorded[0]);
        assert(!bank_in_flight[1] || bank_recorded[1]);
    }
    expert_cpu_finish();
}

static uint64_t read_prompt(unsigned hot_start, unsigned windows) {
    uint64_t before = g_expert_cache_misses;
    for (unsigned window = 0; window < windows; ++window) {
        for (unsigned layer = 0; layer < LAYERS; ++layer) {
            make_tiles(hot_start, windows);
            run_layer(layer);
        }
    }
    return g_expert_cache_misses - before;
}

static uint64_t generate_token(unsigned start) {
    uint64_t before = g_expert_cache_misses;
    for (unsigned i = 0; i < TOP_K; ++i) routed[i] = (start + i) % EXPERTS;
    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        Layer desc = {.offset = layer * EXPERTS * BUNDLE};
        uint32_t *slots = expert_cache_prepare_decode(&desc, layer);
        for (unsigned i = 0; i < TOP_K; ++i)
            assert(slot_key(slots[i]) == layer * EXPERTS + routed[i]);
    }
    return g_expert_cache_misses - before;
}

/* Both halves use 256 busy experts. Each also uses a different 128, so
 * separate rankings retain more than one layer's share of the cache. */
static void make_complementary_tiles(unsigned half) {
    unsigned start = 0;
    tasks.count = 0;
    g_pf_B = PROMPT / 2 - half;
    for (unsigned id = 0; id < EXPERTS; ++id) {
        if (id >= 256 && (id - 256) / 128 != half) continue;
        unsigned picks = id < 256 ? 56 : 16;
        if (half && id == EXPERTS - 1) picks -= TOP_K;
        unsigned end = start + picks;
        for (unsigned pos = start; pos < end; pos += 32)
            tasks.tiles[tasks.count++] = (Tile){id, pos, end, 0};
        start = end;
    }
    assert(start == g_pf_B * TOP_K);
}

static uint64_t read_complementary_halves(void) {
    uint64_t before = g_expert_cache_misses;
    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        expert_cache_begin_layer_pair(pf_installed);
        for (unsigned half = 0; half < 2; ++half) {
            make_complementary_tiles(half);
            run_layer(layer);
        }
        expert_cache_end_layer_pair();
    }
    return g_expert_cache_misses - before;
}

static void test_pair_quota_covers_all_layers(void) {
    Layer desc = {0};
    assert(g_exp_local_layers == LAYERS);
    assert(expert_cache_layer_bucket(30) == 6);
    expert_cache_arm_pair_layers();
    assert(g_exp_local_layers == 2 * LAYERS);
    assert(expert_cache_layer_bucket(6) == 6);
    assert(expert_cache_layer_bucket(30) == 30);
    g_pf_B = 1;
    tasks.count = 0;
    assert(expert_cache_begin_prefill(&desc, 7) == 0);
    assert(g_exp_local_layers == LAYERS);
    assert(g_pf_cur_ld == &desc);
    assert(g_pf_cur_layer == 7);
    printf("pair quota: local layers %u, layer 30 bucket %u, restored layer %u\n",
           g_exp_local_layers, expert_cache_layer_bucket(30), g_pf_cur_layer);
}

static void test_fenced_pair_routes_queue_without_draining_the_stream(void) {
    const Layer desc = {0};
    const uint32_t ids[] = {2, 8, 14};
    expert_cache_arm_pair_layers();
    unsigned syncs = stream_syncs_in_layer;
    uint64_t misses = g_expert_cache_misses;
    for (unsigned pass = 0; pass < 2; ++pass) {
        uint32_t *slots = expert_cache_prepare_host_ids(&desc, 0, ids, 3);
        for (unsigned i = 0; i < 3; ++i)
            assert(slot_key(slots[i]) == ids[i]);
        assert(g_expert_cache_misses == misses + 3);
        assert(stream_syncs_in_layer == syncs);
    }
}

static void test_two_halves_share_one_layer_budget(void) {
    assert(read_complementary_halves() == LAYERS * EXPERTS);
    uint64_t warm = read_complementary_halves();
    printf("complementary halves: %lu warm uploads, budget %u\n",
           warm, LAYERS * (EXPERTS - HOT));
    fflush(stdout);
    assert(warm <= LAYERS * (EXPERTS - HOT));
    assert(generate_token(HOT - TOP_K) == 0);
}

static void test_warm_prompt_keeps_hot_decode_experts(unsigned windows) {
    unsigned hot_start = EXPERTS - HOT;
    assert(read_prompt(hot_start, windows) >= LAYERS * EXPERTS);
    uint64_t warm = read_prompt(hot_start, windows);
    uint64_t decode = generate_token(hot_start);
    printf("%u window(s), warm prompt uploads: %lu, hot decode uploads: %lu\n",
           windows, warm, decode);
    fflush(stdout);
    assert(warm <= windows * LAYERS * (EXPERTS - HOT));
    assert(decode == 0);
}

static int expert_resident(unsigned layer, unsigned expert) {
    int32_t slot = g_exp_key_to_slot[layer * EXPERTS + expert];
    return slot >= 0;
}

static void test_preload_seats_hottest_layer_experts(void) {
    assert(g_ram_ready && g_ram_heat && g_exp_key_to_slot);
    assert(!expert_resident(0, 0));
    expert_cache_preload_hot();
    assert(!expert_resident(0, 0));

    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        for (unsigned expert = 0; expert < TOP_K; ++expert)
            g_ram_heat[layer * EXPERTS + expert] = 20 + expert;
        g_ram_heat[layer * EXPERTS + 100] = 1;
    }
    expert_cache_preload_hot();
    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        for (unsigned expert = 0; expert < TOP_K; ++expert)
            assert(expert_resident(layer, expert));
        assert(expert_resident(layer, 100));
        assert(!expert_resident(layer, 101));
    }
    assert(generate_token(0) == 0);
    printf("preload: hottest experts seated, cold decode hits\n");
}

static void test_cold_decode_promotes_experts(void) {
    read_prompt(EXPERTS - HOT, 1);
    /* The last layer's cold entries are still valid until displaced. */
    uint64_t misses = generate_token(0);
    assert(misses >= (LAYERS - 1) * TOP_K && misses <= LAYERS * TOP_K);
    assert(generate_token(0) == 0);
}

static void test_short_followup_keeps_its_experts(void) {
    read_prompt(EXPERTS - HOT, 1);
    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        g_pf_B = 32;
        tasks.count = TOP_K;
        for (unsigned i = 0; i < TOP_K; ++i)
            tasks.tiles[i] = (Tile){i, 32 * i, 32 * (i + 1), 0};
        run_layer(layer);
    }
    assert(generate_token(0) == 0);
}

static void test_hot_set_can_change(void) {
    read_prompt(EXPERTS - HOT, 1);
    read_prompt(0, 1);
    assert(generate_token(HOT - TOP_K) == 0);
}

static void test_stream_dependencies(void) {
    stream_test_active = 1;

    /* Cold layer: 512 misses batched at 8 experts/bank => 64 joins, 64 copy
     * event records (not 512 per-expert records), and NO mid-layer g_stream sync. */
    make_tiles(0, 1);
    prev_stream_syncs = stream_syncs_in_layer;
    run_layer(0);
    assert(joins == 64 && copy_records == 64 && split_launches == 63);
    assert(stream_syncs_in_layer == prev_stream_syncs + 1); /* only begin_prefill */
    assert(event_count == 8); /* 4 overlap events + 2 copy + 2 table */

    /* Warm layer: all 512 resident => zero copy joins, zero split launches. */
    make_tiles(0, 1);
    unsigned prev_joins = joins, prev_records = copy_records, prev_splits = split_launches;
    run_layer(0);
    assert(joins == prev_joins && copy_records == prev_records && split_launches == prev_splits);

    /* Mixed layer: hot experts resident + cold experts missing => resident wave
     * runs first with zero copy wait, then misses overlap in 8-expert batches. */
    read_prompt(0, 1);
    make_tiles(0, 1);
    prev_joins = joins;
    prev_records = copy_records;
    prev_splits = split_launches;
    prev_stream_syncs = stream_syncs_in_layer;
    run_layer(0);
    unsigned expected_miss_batches = ((EXPERTS - HOT) + 7) / 8;
    assert(joins == prev_joins + expected_miss_batches);
    assert(copy_records == prev_records + expected_miss_batches);
    assert(split_launches == prev_splits + expected_miss_batches);
    assert(stream_syncs_in_layer == prev_stream_syncs + 1);
    assert(event_count == 8);

    stream_test_active = 0;
    printf("stream overlap OK: cold_batches=64 mixed_batches=%u tbl_waits=%u ring_waits=%u\n",
           expected_miss_batches, tbl_waits, ring_waits);
}

static void test_short_followup_uses_stream_overlap(void) {
    stream_test_active = 1;
    /* Warm hot experts, then run a 512-token follow-up (below EXP_LONG_PROMPT=1000
     * but >= EXP_STREAM_OVERLAP_MIN=64): resident wave runs with zero copy waits,
     * misses overlap in 8-expert batches without mid-layer g_stream syncs. */
    read_prompt(0, 1);
    g_pf_B = 512;
    tasks.count = EXPERTS;
    for (unsigned i = 0; i < EXPERTS; ++i)
        tasks.tiles[i] = (Tile){i, i * TOP_K, (i + 1) * TOP_K, 0};
    assert(g_pf_B >= 64 && g_pf_B < 1000);
    unsigned prev_joins = joins, prev_records = copy_records, prev_splits = split_launches;
    unsigned prev_syncs = stream_syncs_in_layer;
    run_layer(0);
    unsigned expected_miss_batches = ((EXPERTS - HOT) + 7) / 8;
    assert(joins == prev_joins + expected_miss_batches);
    assert(copy_records == prev_records + expected_miss_batches);
    assert(split_launches == prev_splits + expected_miss_batches);
    assert(stream_syncs_in_layer == prev_syncs + 1);

    /* Tiny chunk (< 64 tokens) stays on the plain unsplit path. */
    g_pf_B = 32;
    tasks.count = TOP_K;
    for (unsigned i = 0; i < TOP_K; ++i)
        tasks.tiles[i] = (Tile){i, 32 * i, 32 * (i + 1), 0};
    prev_joins = joins;
    prev_records = copy_records;
    prev_splits = split_launches;
    run_layer(0);
    assert(joins == prev_joins && copy_records == prev_records && split_launches == prev_splits);

    stream_test_active = 0;
    printf("short followup stream overlap OK: B=512 batches=%u\n",
           expected_miss_batches);
}

/* A long prompt with CPU misses keeps seated experts on one wave, then
 * copies the rest. The next wave must not rewrite the host task table
 * while the previous table copy is still in flight. */
static void test_overlap_keeps_the_live_task_table(void) {
    enum { ROWS = PROMPT * TOP_K };
    static uint32_t tok[ROWS], flat[ROWS];
    static float weight[ROWS], input[PROMPT * WIDTH], output[PROMPT * WIDTH];
    calibration_ns = 64;
    init_model();
    for (unsigned i = 0; i < ROWS; ++i) {
        tok[i] = i / TOP_K;
        flat[i] = i;
        weight[i] = 1;
    }
    g_d_pf_moe_tok_idx = tok;
    g_d_pf_router = flat;
    g_d_pf_moe_sorted_w = weight;
    g_d_pf_x = input;
    g_d_pf_qkv = output;
    stream_test_active = 1;
    overlap_test_active = 1;
    copy_stream_syncs = 0;
    overlap_copy_waits = 0;
    overlap_tbl_waits = 0;
    overlap_tbl_records = 0;
    overlap_copy_ev[0] = overlap_copy_ev[1] = NULL;
    overlap_tbl_src[0] = overlap_tbl_src[1] = NULL;
    overlap_tbl_seq[0] = overlap_tbl_seq[1] = 0;
    overlap_wave_banks_seen = 0;
    make_tiles(EXPERTS - HOT, 1);
    Layer desc = {.offset = 0};
    unsigned count = tasks.count;
    assert(g_pf_B >= 1000);
    assert(expert_cache_begin_prefill(&desc, 0) == count);
    expert_cpu_submit();
    expert_cache_arm_overlap();
    expert_cache_prefer_resident();
    unsigned tiles, waves = 0, rows = 0;
    while ((tiles = expert_cache_next_prefill_wave())) {
        waves++;
        rows += tiles;
    }
    expert_cpu_finish();
    /* Next layer begin must drain all remaining overlap events without a full
     * copy-stream sync. Restore the mock source table first because simulated
     * HtoD wave copies write into the same `tasks` buffer. */
    make_tiles(EXPERTS - HOT, 1);
    assert(expert_cache_begin_prefill(&desc, 1) == count);
    stream_test_active = 0;
    overlap_test_active = 0;
    assert(waves > 1);
    assert(copy_stream_syncs == 0);
    assert(overlap_wave_banks_seen == 3u);
    assert(overlap_tbl_seq[0] > 0 && overlap_tbl_seq[1] > 0);
    assert(overlap_tbl_records == waves);
    assert(overlap_copy_waits > 0 && overlap_tbl_waits > 0);
    assert(!bank_in_flight[0] && !bank_in_flight[1]);
    assert(!overlap_tbl_src[0] && !overlap_tbl_src[1]);
    printf("overlap double-buffer ok: waves=%u tiles=%u tbl0=%u tbl1=%u copy_waits=%u tbl_waits=%u copy_syncs=%u\n",
           waves, rows, overlap_tbl_seq[0], overlap_tbl_seq[1],
           overlap_copy_waits, overlap_tbl_waits, copy_stream_syncs);
}

/* A 4096-token prompt must cross the long-prompt line and split into
 * overlap batches. Each batch owns only its own rows; the pitch the down
 * kernel uses is still the full sorted-row count. */
static void test_long_prompt_quantizes_each_row_once(void) {
    stream_test_active = 1;
    make_tiles(0, 1);
    assert(g_pf_B == PROMPT);
    assert(g_pf_B >= 1000);
    uint32_t full = g_pf_B * TOP_K;
    uint32_t pitch = (full + 31u) & ~31u;
    Layer desc = {.offset = 0};
    unsigned count = tasks.count;
    assert(expert_cache_begin_prefill(&desc, 0) == count);
    expert_cpu_submit();
    expert_cache_prefer_resident();
    unsigned tiles, waves = 0;
    uint32_t rows = 0, widest = 0;
    while ((tiles = expert_cache_next_prefill_wave())) {
        uint32_t wave_rows = 0;
        for (unsigned i = 0; i < tiles; ++i) {
            uint32_t pos = tasks.tiles[i].start;
            uint32_t end = tasks.tiles[i].end;
            uint32_t stop = pos + 32u;
            if (end < stop) stop = end;
            assert(stop > pos && stop <= full);
            wave_rows += stop - pos;
        }
        uint32_t wave_pitch = (wave_rows + 31u) & ~31u;
        assert(wave_pitch != pitch);
        assert(wave_rows < full);
        if (wave_rows > widest) widest = wave_rows;
        rows += wave_rows;
        waves++;
    }
    expert_cpu_finish();
    stream_test_active = 0;
    assert(waves > 1);
    assert(rows == full);
    assert(widest * 8u < full);
    printf("long prompt quant: waves=%u rows=%u widest=%u full=%u pitch=%u\n",
           waves, rows, widest, full, pitch);
}

static void test_peer_cpu_completion(void) {
    /* A fast CPU calibration and a small fixed cache select the rare queue. */
    calibration_ns = 64;
    g_expert_cache_budget_mb = 1;
    init_model();
    pf_installed = 1;
    Layer desc = {0};
    uint32_t index = 0;
    float weight = 1, input[WIDTH] = {0}, output[WIDTH] = {1};
    g_d_pf_moe_tok_idx = g_d_pf_router = &index;
    g_d_pf_moe_sorted_w = &weight;
    g_d_pf_x = input;
    g_d_pf_qkv = output;
    g_cfg_topk = g_pf_B = tasks.count = 1;
    tasks.tiles[0] = (Tile){0, 0, 1, 0};
    assert(expert_cache_begin_prefill(&desc, 0) == 1);
    expert_cpu_submit();
    assert(!expert_cache_next_prefill_wave());
    alarm(5); /* A completion credited to device zero leaves device one blocked. */
    expert_cpu_finish();
    alarm(0);
    assert(output[0] == 0);
}

static void test_cpu_completes_successive_specialists(void) {
    calibration_ns = 64;
    g_expert_cache_budget_mb = 1;
    init_model();
    Layer desc = {0};
    uint32_t indices[] = {0, 1};
    float weights[] = {1, 1}, input[2 * WIDTH] = {0}, output[2 * WIDTH];
    for (unsigned i = 0; i < 2 * WIDTH; ++i) output[i] = 1;
    g_d_pf_moe_tok_idx = g_d_pf_router = indices;
    g_d_pf_moe_sorted_w = weights;
    g_d_pf_x = input;
    g_d_pf_qkv = output;
    g_cfg_topk = 1;
    g_pf_B = tasks.count = 2;
    tasks.tiles[0] = (Tile){0, 0, 1, 0};
    tasks.tiles[1] = (Tile){1, 1, 2, 0};
    assert(expert_cache_begin_prefill(&desc, 0) == 2);
    expert_cpu_submit();
    assert(!expert_cache_next_prefill_wave());
    expert_cpu_finish();
    for (unsigned i = 0; i < 2 * WIDTH; ++i) assert(output[i] == 0);
}

static uint64_t run_scan_benchmark(uint32_t policy) {
    /* Use the 1 MiB budget (606 slots) and scan well past full capacity. */
    g_expert_cache_budget_mb = 1;
    g_exp_evict_policy = policy;
    init_model();
    expert_cache_reset_stats();
    assert(g_local_slots > 32);
    Layer desc = {.offset = 0};
    /* Warm 8 hot experts on layer 0 repeatedly so they enter protected. */
    for (unsigned rep = 0; rep < 3; ++rep) {
        for (unsigned i = 0; i < TOP_K; ++i) routed[i] = i;
        expert_cache_prepare_decode(&desc, 0);
    }
    /* Stream strictly more than g_local_slots distinct one-off experts. */
    unsigned scan_steps = (unsigned)(g_local_slots / TOP_K) + 16;
    for (unsigned step = 0; step < scan_steps; ++step) {
        unsigned layer = (step % (LAYERS - 1)) + 1;
        unsigned base = 100 + (step / (LAYERS - 1)) * TOP_K;
        Layer ldesc = {.offset = layer * EXPERTS * BUNDLE};
        for (unsigned i = 0; i < TOP_K; ++i) routed[i] = (base + i) % EXPERTS;
        expert_cache_prepare_decode(&ldesc, layer);
    }
    /* Return to the hot set and measure misses. */
    uint64_t before = g_expert_cache_misses;
    for (unsigned i = 0; i < TOP_K; ++i) routed[i] = i;
    expert_cache_prepare_decode(&desc, 0);
    return g_expert_cache_misses - before;
}

static void test_slru_protects_hot_set_from_one_off_scan(void) {
    uint64_t lru_misses = run_scan_benchmark(0);
    uint64_t slru_misses = run_scan_benchmark(1);
    printf("scan survival: LRU misses=%lu/%u, SLRU+TinyLFU misses=%lu/%u\n",
           lru_misses, TOP_K, slru_misses, TOP_K);
    assert(lru_misses == TOP_K);
    assert(slru_misses == 0);
}

static void test_tinylfu_frequency_tracks_and_ages(void) {
    g_expert_cache_budget_mb = 1;
    g_exp_evict_policy = 1;
    init_model();
    Layer desc = {.offset = 0};
    for (unsigned rep = 0; rep < 5; ++rep) {
        for (unsigned i = 0; i < TOP_K; ++i) routed[i] = i;
        expert_cache_prepare_decode(&desc, 0);
    }
    uint32_t peak = expert_cache_freq_of(0);
    assert(peak == 5);
    /* Exceed aging window (8 * g_local_slots accesses) using other experts. */
    unsigned aging_steps = (unsigned)g_local_slots + 16;
    for (unsigned step = 0; step < aging_steps; ++step) {
        unsigned layer = (step % (LAYERS - 1)) + 1;
        Layer ldesc = {.offset = layer * EXPERTS * BUNDLE};
        for (unsigned i = 0; i < TOP_K; ++i) routed[i] = 50 + (step % 40) * TOP_K + i;
        expert_cache_prepare_decode(&ldesc, layer);
    }
    uint32_t aged = expert_cache_freq_of(0);
    assert(aged < peak);
    printf("tinylfu aging: peak=%u aged=%u\n", peak, aged);
}

static void test_eviction_churn_counts_occupied_replacements_only(void) {
    g_expert_cache_budget_mb = 1;
    g_exp_evict_policy = 0;
    init_model();
    expert_cache_reset_stats();
    assert(g_expert_cache_evictions == 0);
    /* Fill exactly g_local_slots with unique keys: zero evictions allowed. */
    unsigned fill_full_steps = (unsigned)(g_local_slots / TOP_K);
    unsigned rem = (unsigned)(g_local_slots % TOP_K);
    for (unsigned step = 0; step < fill_full_steps; ++step) {
        unsigned layer = step % LAYERS;
        unsigned base = (step / LAYERS) * TOP_K;
        Layer desc = {.offset = layer * EXPERTS * BUNDLE};
        for (unsigned i = 0; i < TOP_K; ++i) routed[i] = base + i;
        expert_cache_prepare_decode(&desc, layer);
    }
    assert(g_expert_cache_evictions == 0);
    /* Push rem + TOP_K more unique keys: exactly TOP_K slots must be evicted. */
    unsigned overflow_base = 400;
    Layer over_desc = {.offset = 0};
    for (unsigned i = 0; i < TOP_K; ++i) routed[i] = overflow_base + i;
    expert_cache_prepare_decode(&over_desc, 0);
    uint64_t expected_evictions = TOP_K > rem ? (TOP_K - rem) : 0;
    assert(g_expert_cache_evictions == expected_evictions);
    uint64_t summed = 0;
    for (unsigned k = 0; k < LAYERS * EXPERTS; ++k)
        summed += expert_cache_evictions_of(k);
    assert(summed == expected_evictions);
    /* Verify the very first keys inserted on layer 0 were evicted first. */
    for (unsigned i = 0; i < expected_evictions; ++i)
        assert(expert_cache_evictions_of(i) == 1);
    expert_cache_reset_stats();
    assert(g_expert_cache_evictions == 0);
    assert(expert_cache_evictions_of(0) == 0);
    printf("eviction churn telemetry ok (slots=%lu evicted=%lu)\n",
           g_local_slots, expected_evictions);
}

#ifdef PREFILL_WIDE
extern int expert_cache_borrow_windows(size_t primary, size_t peer, void **buffers);
extern void expert_cache_return_windows(void);
enum { GATE_BYTES = WIDTH * WIDTH, LOAN_SLOTS = TOP_K * 2 };

static void test_loan_rejection_preserves_both_cards(uint32_t *planes[2]) {
    void *windows[2] = {NULL, NULL};
    assert(!expert_cache_borrow_windows(GATE_BYTES, SIZE_MAX, windows));
    assert(!expert_cache_borrow_windows(0, GATE_BYTES, windows));
    assert(!windows[0] && !windows[1]);
    for (int d = 0; d < 2; ++d) {
        gate_weights = planes[d];
        assert(g_local_slots == TOTAL_SLOTS);
        assert(generate_token(0) == 0);
        swap_expert_cache();
    }
}

static void test_loan_roundtrip(uint32_t *planes[2], unsigned start) {
    void *windows[2];
    size_t bytes = LOAN_SLOTS * GATE_BYTES;
    uint64_t before = g_expert_cache_evictions;
    assert(expert_cache_borrow_windows(bytes - 1, bytes / 2, windows));
    assert(!expert_cache_borrow_windows(bytes, bytes, windows));
    assert(g_expert_cache_evictions - before == LOAN_SLOTS + LOAN_SLOTS / 2);
    for (int d = 0; d < 2; ++d) {
        unsigned borrowed_slots = LOAN_SLOTS >> d;
        gate_weights = planes[d];
        assert(g_local_slots == TOTAL_SLOTS - borrowed_slots);
        assert(windows[d] == (uint8_t *)planes[d] + GATE_BYTES * g_local_slots);
        memset(windows[d], 0xa5, bytes >> d);
        assert(generate_token(start) == borrowed_slots);
        assert(generate_token(start) == 0);
        for (size_t i = 0; i < (bytes >> d); ++i)
            assert(((uint8_t *)windows[d])[i] == 0xa5);
        swap_expert_cache();
    }
    expert_cache_return_windows();
    expert_cache_return_windows();
    for (int d = 0; d < 2; ++d) {
        gate_weights = planes[d];
        assert(g_local_slots == TOTAL_SLOTS);
        assert(generate_token(start) == 0);
        swap_expert_cache();
    }
}

static void test_window_loans(uint32_t policy) {
    uint32_t *planes[2];
    g_exp_evict_policy = policy;
    for (int d = 0; d < 2; ++d) {
        gate_weights = NULL;
        init_model();
        planes[d] = gate_weights;
        assert(generate_token(0) == LAYERS * TOP_K);
        assert(generate_token(0) == 0);
        swap_expert_cache();
    }
    test_loan_rejection_preserves_both_cards(planes);
    test_loan_roundtrip(planes, 0);
    for (int d = 0; d < 2; ++d) {
        gate_weights = planes[d];
        assert(generate_token(TOP_K) == LAYERS * TOP_K);
        assert(generate_token(TOP_K) == 0);
        swap_expert_cache();
    }
    test_loan_roundtrip(planes, TOP_K);
    printf("dual GPU window loans: policy %u, all %u slots restored per card\n",
           policy, TOTAL_SLOTS);
}
#endif

static uint64_t cache_leftover_bytes(uint64_t free_bytes) {
    return free_bytes - g_local_slots * g_exp_bundle_bytes;
}

static void test_gpu1_keeps_the_vision_reserve(void) {
    gpu1_gets_vision_room = 1;
    uint64_t gpu0_free = cuda_free_bytes();
    init_model();
    assert(g_local_slots == TOTAL_SLOTS);
    uint64_t gpu0_left = cache_leftover_bytes(gpu0_free);
    assert(gpu0_left >= (uint64_t)HEADROOM - (uint64_t)SWAP_SLOTS * BUNDLE);
    assert(gpu0_left < VISION_HEADROOM);

    uint64_t gpu1_free = cuda_free_bytes();
    init_model();
    assert(g_local_slots == TOTAL_SLOTS);
    uint64_t gpu1_left = cache_leftover_bytes(gpu1_free);
    /* Spare slots were reserved on top of the vision headroom. */
    assert(gpu1_left >= VISION_HEADROOM);
    assert(gpu1_left >= VISION_PEAK);
    printf("vision reserve: GPU 0 leftover=%lu GPU 1 leftover=%lu slots=%lu\n",
           gpu0_left, gpu1_left, g_local_slots);
}

static void test_gpu1_parks_and_restores_the_full_cache(void) {
    uint8_t *model;
    uint64_t gpu0_slots;
    uint64_t gpu1_slots;
    uint64_t both_slots;

    g_vision_dynamic = 1;
    gpu1_gets_vision_room = 0;
    cache_on_peer = 0;
    init_model();
    gpu0_slots = g_local_slots;
    assert(gpu0_slots == TOTAL_SLOTS);
    swap_expert_cache();
    cache_on_peer = 1;
    init_model();
    gpu1_slots = g_local_slots;
    assert(gpu1_slots == TOTAL_SLOTS);
    swap_expert_cache();
    cache_on_peer = 0;
    both_slots = g_expert_cache_slots;
    assert(both_slots == gpu0_slots + gpu1_slots);

    model = calloc(1, HEADER + LAYERS * EXPERTS * BUNDLE);
    assert(model);
    memcpy(model + 108, &g_cfg_flags, 4);
    memcpy(model + 216, &(uint64_t){HEADER}, 8);
    memcpy(model + 232, &(uint64_t){BUNDLE}, 8);
    vision_cache_bind(model);
    assert(vision_cache_park_gpu1() == 1);
    assert(vision_cache_is_parked());
    assert(g_expert_cache_slots == gpu0_slots);
    assert(vision_cache_restore_gpu1() == 1);
    assert(!vision_cache_is_parked());
    assert(g_expert_cache_slots == both_slots);
    swap_expert_cache();
    assert(g_local_slots == gpu1_slots);
    swap_expert_cache();
    free(model);
    g_vision_dynamic = 0;
    gpu1_gets_vision_room = 1;
    printf("dynamic vision: GPU 1 slots=%lu parked and restored\n", gpu1_slots);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
#ifdef PREFILL_WIDE
    if (!strcmp(argv[1], "loan") || !strcmp(argv[1], "loan_lru")) {
        test_window_loans(!strcmp(argv[1], "loan"));
        return 0;
    }
#endif
    if (!strcmp(argv[1], "successive")) {
        test_cpu_completes_successive_specialists();
        return 0;
    }
    if (!strcmp(argv[1], "peer")) {
        test_peer_cpu_completion();
        return 0;
    }
    if (!strcmp(argv[1], "overlap")) {
        test_overlap_keeps_the_live_task_table();
        return 0;
    }
    if (!strcmp(argv[1], "slru_scan")) {
        test_slru_protects_hot_set_from_one_off_scan();
        return 0;
    }
    if (!strcmp(argv[1], "tinylfu_age")) {
        test_tinylfu_frequency_tracks_and_ages();
        return 0;
    }
    if (!strcmp(argv[1], "evictions")) {
        test_eviction_churn_counts_occupied_replacements_only();
        return 0;
    }
    if (!strcmp(argv[1], "preload")) {
        init_model();
        test_preload_seats_hottest_layer_experts();
        return 0;
    }
    if (!strcmp(argv[1], "vision")) {
        test_gpu1_keeps_the_vision_reserve();
        return 0;
    }
    if (!strcmp(argv[1], "vision_dynamic")) {
        test_gpu1_parks_and_restores_the_full_cache();
        return 0;
    }
    init_model();
    if (!strcmp(argv[1], "single")) test_warm_prompt_keeps_hot_decode_experts(1);
    else if (!strcmp(argv[1], "split")) test_warm_prompt_keeps_hot_decode_experts(2);
    else if (!strcmp(argv[1], "halves")) test_two_halves_share_one_layer_budget();
    else if (!strcmp(argv[1], "pairquota")) test_pair_quota_covers_all_layers();
    else if (!strcmp(argv[1], "pairroutes")) test_fenced_pair_routes_queue_without_draining_the_stream();
    else if (!strcmp(argv[1], "spills")) test_cold_decode_promotes_experts();
    else if (!strcmp(argv[1], "short")) test_short_followup_keeps_its_experts();
    else if (!strcmp(argv[1], "rerank")) test_hot_set_can_change();
    else if (!strcmp(argv[1], "stream")) test_stream_dependencies();
    else if (!strcmp(argv[1], "short_stream")) test_short_followup_uses_stream_overlap();
    else if (!strcmp(argv[1], "long")) test_long_prompt_quantizes_each_row_once();
    else return 2;
    return 0;
}
