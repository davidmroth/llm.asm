/* Exercise the real two-thread scheduler with in-memory device boundaries. */
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { CAPACITY = 64, START = 256, LAYERS = 4, LD_SIZE = 288 };
static uint32_t input[2 * CAPACITY], primary[CAPACITY], peer[CAPACITY], ple[CAPACITY];
static uint32_t descriptors[LAYERS][LD_SIZE / 4];
static unsigned visits[LAYERS][2], copies, staged, serial, order[2][4], count[2];
static int reject_alloc;
uint8_t g_dual_gpu = 1, pf_profile, pf_active, g_pf_dump;
uint32_t g_cfg_nlayers = LAYERS, split_layer = 2, g_cfg_hc_d = 1, g_cfg_hidden = 1;
uint32_t g_pf_B, g_pf_start_pos, g_exp_gpu_keep = 1;
uint32_t g_pf_cur_layer, g_pf_wave_total, g_pf_wave_cursor;
uint64_t g_pf_capacity = CAPACITY, peer_bytes = 1, g_expert_cache_budget_mb;
void *g_layer_descs = descriptors, *g_stream, *g_q2_path, *g_pf_cur_ld;
void *g_d_pf_h = primary, *g_d_pf_ple_emb = ple;
void *peer_pf[17] = {[0] = peer, [16] = ple}, *peer_rt[2];
extern uint32_t pf_installed;
extern uint8_t g_pf_force_serial, g_pf_pipeline;
extern void prefill_pair_reserve(unsigned);
extern unsigned engine_prefill_group(uint32_t *, unsigned, unsigned);
extern void prefill_note_swap(void), prefill_yield_sync(void *);
extern int prefill_yield_event(void *);
static unsigned yield_events;

/* This scheduler harness has no CUDA context or pending timing events. */
uint8_t moe_enabled, moe_parallel;
uint64_t sys_clock_ns(void) { abort(); }
void moe_window_wait(uint64_t start) { (void)start; abort(); }
void moe_collect(void) {}

void swap_device(void) {
    void *h = g_d_pf_h, *embedding = g_d_pf_ple_emb;
    g_d_pf_h = peer_pf[0];
    g_d_pf_ple_emb = peer_pf[16];
    peer_pf[0] = h;
    peer_pf[16] = embedding;
    prefill_note_swap();
}

int cuMemAlloc_v2(void **ptr, size_t bytes) {
    if (reject_alloc) return 2;
    *ptr = calloc(1, bytes);
    return *ptr ? 0 : 2;
}
int cuCtxSetCurrent(void *ctx) { (void)ctx; return 0; }
void cuda_stream_sync(void *stream) { (void)stream; }
int cuEventSynchronize(void *event) { (void)event; ++yield_events; return 0; }
void cuda_check_or_die(int code) { assert(!code); }
void cuEventCreate(void) { abort(); }
void prefill_dump_residual(void) { abort(); }
int cuMemcpyDtoDAsync_v2(void *dst, void *src, size_t bytes, void *stream) {
    assert(pf_installed == 1 && bytes == sizeof(primary) && stream == g_stream);
    assert(dst != src);
    memcpy(dst, src, bytes);
    ++copies;
    return 0;
}

void engine_prefill_chunk(uint32_t *tokens, unsigned start, unsigned length) {
    assert(tokens == input && start == START && length <= CAPACITY);
    ++serial;
}

void prefill_stage_inputs(uint32_t *tokens) {
    assert(!pf_installed && tokens == input + staged * CAPACITY);
    assert(g_pf_start_pos == START + staged * CAPACITY);
    memcpy(g_d_pf_h, tokens, sizeof(primary));
    memcpy(g_d_pf_ple_emb, tokens, sizeof(primary));
    ++staged;
}

void prefill_layer_range(unsigned lo, unsigned hi, unsigned linear, unsigned full) {
    unsigned device = pf_installed, chunk = (g_pf_start_pos - START) / CAPACITY;
    assert(g_pf_pipeline && chunk < 2 && g_pf_B == CAPACITY);
    assert(lo / 2 == device && hi <= (device + 1) * 2);
    assert(linear == (lo + 1) / 2 && full == lo / 2);
    for (unsigned layer = lo; layer < hi; ++layer) {
        assert(!visits[layer][chunk]++);
        if (chunk) assert(visits[layer][0]);
        if (layer) assert(visits[layer - 1][chunk]);
        order[device][count[device]++] = 2 * layer + chunk;
        prefill_yield_sync(g_stream);
        assert(prefill_yield_event(NULL) == 0);
        assert(device == pf_installed && g_pf_start_pos == START + chunk * CAPACITY);
        uint32_t *rows = g_d_pf_h, *embedding = g_d_pf_ple_emb;
        for (unsigned i = 0; i < CAPACITY; ++i) {
            uint32_t token = input[chunk * CAPACITY + i];
            assert(rows[i] == token + layer && embedding[i] == token);
            ++rows[i];
        }
    }
}

static void test_safe_fallback(void) {
    reject_alloc = 1;
    prefill_pair_reserve(0);
    assert(engine_prefill_group(input, START, 2 * CAPACITY) == CAPACITY);
    reject_alloc = 0;
    prefill_pair_reserve(0);
    prefill_pair_reserve(1);
    assert(engine_prefill_group(input, START, CAPACITY - 1) == CAPACITY - 1);
    assert(engine_prefill_group(input, START, 2 * CAPACITY - 1) == CAPACITY);
    g_pf_force_serial = 1;
    assert(engine_prefill_group(input, START, 2 * CAPACITY) == CAPACITY);
    g_pf_force_serial = 0;
    assert(serial == 4 && !staged && !copies);
}

static void test_pair(unsigned layered) {
    staged = copies = 0;
    memset(count, 0, sizeof(count));
    memset(visits, 0, sizeof(visits));
    assert(engine_prefill_group(input, START, 3 * CAPACITY) == 2 * CAPACITY);
    assert(staged == 2 && copies == 2 && !g_pf_pipeline && !pf_installed);
    assert(g_d_pf_h == primary && g_d_pf_ple_emb == ple && peer_pf[0] == peer);
    assert(!g_pf_B && !g_pf_start_pos);
    for (unsigned device = 0; device < 2; ++device) {
        assert(count[device] == 4);
        assert(order[device][1] == 4 * device + (layered ? 1 : 2));
    }
}

int main(int argc, char **argv) {
    assert(argc == 2);
    alarm(10);
    descriptors[1][0] = descriptors[3][0] = 1;
    for (unsigned i = 0; i < 2 * CAPACITY; ++i) input[i] = i + 10;
    test_safe_fallback();
    for (unsigned i = 0; i < 20; ++i) test_pair(!strcmp(argv[1], "layered"));
    return 0;
}
