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
static unsigned active_pair[2], paired_windows[2];
static unsigned window_start[2], window_size[2];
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
void *cuda_try_alloc(size_t bytes) {
    void *ptr = 0;
    return cuMemAlloc_v2(&ptr, bytes) ? 0 : ptr;
}
void *cuda_alloc(size_t bytes) {
    return cuda_try_alloc(bytes);
}
void write_cstr(int fd, const char *text) { (void)fd; (void)text; }
void write_u64(int fd, uint64_t value) { (void)fd; (void)value; }
int cuCtxSetCurrent(void *ctx) { (void)ctx; return 0; }
void cuda_stream_sync(void *stream) { (void)stream; }
void cuda_free(void *ptr) { (void)ptr; }
int cuEventSynchronize(void *event) { (void)event; ++yield_events; return 0; }
void cuda_check_or_die(int code) { assert(!code); }
int cuEventCreate(void **event, unsigned flags) {
    (void)flags;
    *event = event;
    return 0;
}
int cuEventDestroy_v2(void *event) { (void)event; return 0; }
void prefill_dump_residual(void) { abort(); }
int cuMemcpyDtoDAsync_v2(void *dst, void *src, size_t bytes, void *stream) {
    assert(bytes == (size_t)g_pf_B * sizeof(uint32_t) && stream == g_stream);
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
    unsigned offset = g_pf_start_pos - START;
    assert(!pf_installed && tokens == input + offset);
    assert(staged < 2 && offset == (staged ? window_size[0] : 0));
    window_start[staged] = offset;
    window_size[staged] = g_pf_B;
    memcpy(g_d_pf_h, tokens, (size_t)g_pf_B * sizeof(uint32_t));
    memcpy(g_d_pf_ple_emb, tokens, (size_t)g_pf_B * sizeof(uint32_t));
    ++staged;
}

/* The simulated device accepts one pair of adjacent windows per layer. */
void expert_cache_begin_layer_pair(unsigned device) {
    assert(device == pf_installed && !active_pair[device]);
    active_pair[device] = 1;
    paired_windows[device] = 0;
}

void expert_cache_end_layer_pair(void) {
    assert(active_pair[pf_installed] && paired_windows[pf_installed] == 2);
    active_pair[pf_installed] = 0;
}

void prefill_layer_range(unsigned lo, unsigned hi, unsigned linear, unsigned full) {
    unsigned device = pf_installed;
    unsigned chunk = g_pf_start_pos != START;
    assert(g_pf_pipeline && chunk < 2);
    assert(active_pair[device] == (hi == lo + 1));
    if (active_pair[device]) {
        assert(paired_windows[device] == chunk);
        ++paired_windows[device];
    }
    assert(g_pf_B == window_size[chunk] && g_pf_B <= CAPACITY);
    assert(lo / 2 == device && hi <= (device + 1) * 2);
    assert(linear == (lo + 1) / 2 && full == lo / 2);
    for (unsigned layer = lo; layer < hi; ++layer) {
        assert(!visits[layer][chunk]++);
        if (chunk) assert(visits[layer][0]);
        if (layer) assert(visits[layer - 1][chunk]);
        if (device == 1 && layer == split_layer)
            assert(copies >= chunk + 1);
        order[device][count[device]++] = 2 * layer + chunk;
        prefill_yield_sync(g_stream);
        assert(prefill_yield_event(NULL) == 0);
        assert(device == pf_installed && g_pf_start_pos == START + window_start[chunk]);
        unsigned offset = g_pf_start_pos - START;
        uint32_t *rows = g_d_pf_h, *embedding = g_d_pf_ple_emb;
        for (unsigned i = 0; i < g_pf_B; ++i) {
            uint32_t token = input[offset + i];
            assert(rows[i] == token + layer && embedding[i] == token);
            ++rows[i];
        }
    }
}

static void test_safe_fallback(void) {
    reject_alloc = 1;
    prefill_pair_reserve(0);
    assert(engine_prefill_group(input, START, 2 * CAPACITY) == CAPACITY);
    assert(serial == 1);
    reject_alloc = 0;
    prefill_pair_reserve(0);
    prefill_pair_reserve(1);
    assert(engine_prefill_group(input, START, CAPACITY - 1) == CAPACITY - 1);
    assert(serial == 2);
    g_exp_gpu_keep = 0;
    assert(engine_prefill_group(input, START, 2 * CAPACITY - 1) == CAPACITY);
    g_exp_gpu_keep = 1;
    serial = 0;
    g_pf_force_serial = 1;
    assert(engine_prefill_group(input, START, 2 * CAPACITY) == CAPACITY);
    g_pf_force_serial = 0;
    assert(serial == 1);
}

static void test_prompt_sized_grant(void) {
    /* The final prompt token is reserved for decode, e.g. 8192 - 1. */
    staged = copies = serial = 0;
    memset(count, 0, sizeof(count));
    memset(visits, 0, sizeof(visits));
    assert(engine_prefill_group(input, START, 2 * CAPACITY - 1) == 2 * CAPACITY - 1);
    assert(!serial && copies == 2 && staged == 2);
    assert(window_size[0] == CAPACITY && window_size[1] == CAPACITY - 1);
    assert(g_d_pf_h == primary && peer_pf[0] == peer);
}

static void test_one_chunk(void) {
    /* Layer order: half 2 of a layer runs before the next layer, while the
       first half's specialists are still loaded. */
    static const unsigned expect[2][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}};
    g_exp_gpu_keep = 0;
    staged = copies = serial = 0;
    memset(count, 0, sizeof(count));
    memset(visits, 0, sizeof(visits));
    assert(engine_prefill_group(input, START, CAPACITY) == CAPACITY);
    assert(!serial && staged == 2 && copies == 2);
    g_exp_gpu_keep = 1;
    staged = copies = serial = 0;
    memset(count, 0, sizeof(count));
    memset(visits, 0, sizeof(visits));
    assert(engine_prefill_group(input, START, CAPACITY) == CAPACITY);
    assert(!serial && staged == 2 && copies == 2 && !g_pf_pipeline && !pf_installed);
    for (unsigned device = 0; device < 2; ++device) {
        assert(!active_pair[device]);
        assert(count[device] == 4);
        for (unsigned step = 0; step < 4; ++step)
            assert(order[device][step] == expect[device][step]);
    }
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
        assert(!active_pair[device]);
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
    if (!strcmp(argv[1], "layered")) test_prompt_sized_grant();
    test_one_chunk();
    for (unsigned i = 0; i < 20; ++i) test_pair(!strcmp(argv[1], "layered"));
    return 0;
}
