/* Exercise the real two-thread scheduler with in-memory device boundaries. */
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { CAPACITY = 8192, START = 256, LAYERS = 4, LD_SIZE = 288, WINDOWS = 4 };
static uint32_t input[WINDOWS * CAPACITY], primary[CAPACITY], peer[CAPACITY], ple[CAPACITY];
static uint32_t descriptors[LAYERS][LD_SIZE / 4];
static unsigned visits[LAYERS][WINDOWS], copies, staged, serial, order[2][2 * WINDOWS], count[2];
static unsigned active_pair[2], paired_windows[2];
static unsigned window_start[WINDOWS], window_size[WINDOWS], expected_windows = 2;
static unsigned recorded, waited, prefetched[2];
static void *fences[WINDOWS];
static int reject_alloc, reject_thread;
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
extern void prefill_pair_release(unsigned);
extern unsigned prefill_consume(uint32_t *, unsigned, unsigned);
extern void release_handoff(void);
extern unsigned engine_prefill_group(uint32_t *, unsigned, unsigned);
extern void prefill_note_swap(void), prefill_yield_sync(void *);
extern int prefill_yield_event(void *);
extern void prefill_yield_memcpy(void *, const void *, uint64_t);
static unsigned yield_events;
static uint8_t stage_src[2][259], stage_dst[2][259];

/* This scheduler harness has no CUDA context or pending timing events. */
uint8_t moe_enabled, moe_parallel;
uint64_t sys_clock_ns(void) { abort(); }
void moe_window_wait(uint64_t start) { (void)start; abort(); }
void moe_collect(void) {}

extern int __real_pthread_create(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
int __wrap_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                          void *(*start)(void *), void *arg) {
    if (reject_thread) return EAGAIN;
    return __real_pthread_create(thread, attr, start, arg);
}

#ifdef PREFILL_WIDE
static int reject_loan;
static void *borrowed[2];
static unsigned returns;

int expert_cache_borrow_windows(size_t primary_bytes, size_t peer_bytes, void **buffers) {
    assert(!borrowed[0] && !borrowed[1] && !pf_installed && !g_pf_pipeline);
    if (reject_loan) return 0;
    assert(primary_bytes <= 3 * sizeof(primary) && peer_bytes <= 2 * sizeof(peer));
    buffers[0] = borrowed[0] = calloc(1, primary_bytes);
    buffers[1] = borrowed[1] = calloc(1, peer_bytes);
    assert(borrowed[0] && borrowed[1]);
    return 1;
}

void expert_cache_return_windows(void) {
    assert(!pf_installed && !g_pf_pipeline && borrowed[0] && borrowed[1]);
    assert(reject_thread || (waited == WINDOWS && visits[LAYERS-1][WINDOWS-1]));
    free(borrowed[0]);
    free(borrowed[1]);
    borrowed[0] = borrowed[1] = NULL;
    ++returns;
}
#endif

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
void cuda_free(void *ptr) { free(ptr); }
int cuEventRecord(void *event, void *stream) {
    assert(event && recorded < WINDOWS && stream == g_stream && !pf_installed);
    for (unsigned i = 0; i < recorded; ++i) assert(fences[i] != event);
    fences[recorded++] = event;
    return 0;
}
int cuEventSynchronize(void *event) {
    if (event) {
        assert(waited < WINDOWS && fences[waited] == event);
        ++waited;
    } else {
        ++yield_events;
    }
    return 0;
}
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
    if (expected_windows == WINDOWS) assert(waited == copies + 1);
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
    assert(staged < expected_windows);
    assert(offset == (staged ? window_start[staged-1] + window_size[staged-1] : 0));
    window_start[staged] = offset;
    window_size[staged] = g_pf_B;
    memcpy(g_d_pf_h, tokens, (size_t)g_pf_B * sizeof(uint32_t));
    memcpy(g_d_pf_ple_emb, tokens, (size_t)g_pf_B * sizeof(uint32_t));
    ++staged;
}

void expert_ram_prefetch_layer(void *descriptor, unsigned layer) {
    assert(expected_windows == WINDOWS);
    assert(layer == 2 * pf_installed + 1 && descriptor == descriptors[layer]);
    assert(visits[layer - 1][0] && !visits[layer - 1][1]);
    assert(!prefetched[pf_installed]++);
}

/* A layer's retention decision spans all adjacent windows. */
void expert_cache_begin_layer_pair(unsigned device) {
    assert(device == pf_installed && !active_pair[device]);
    active_pair[device] = 1;
    paired_windows[device] = 0;
}

void expert_cache_end_layer_pair(void) {
    assert(active_pair[pf_installed] && paired_windows[pf_installed] == expected_windows);
    active_pair[pf_installed] = 0;
}

void prefill_layer_range(unsigned lo, unsigned hi, unsigned linear, unsigned full) {
    unsigned device = pf_installed;
    unsigned chunk = 0;
    while (chunk < staged && window_start[chunk] != g_pf_start_pos - START) ++chunk;
    assert(g_pf_pipeline && chunk < staged);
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
        if (chunk) assert(visits[layer][chunk - 1]);
        if (layer) assert(visits[layer - 1][chunk]);
        if (device == 1 && layer == split_layer)
            assert(copies >= chunk + 1);
        order[device][count[device]++] = expected_windows * layer + chunk;
        prefill_yield_sync(g_stream);
        assert(prefill_yield_event(NULL) == 0);
        memset(stage_dst[device], 0xAA, sizeof(stage_dst[device]));
        prefill_yield_memcpy(stage_dst[device], stage_src[device], sizeof(stage_dst[device]));
        assert(!memcmp(stage_dst[device], stage_src[device], sizeof(stage_dst[device])));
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
    assert(engine_prefill_group(input, START, 63) == 63);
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

static void reset_windows(unsigned windows) {
    expected_windows = windows;
    staged = copies = recorded = waited = serial = 0;
    memset(prefetched, 0, sizeof(prefetched));
    memset(fences, 0, sizeof(fences));
    memset(count, 0, sizeof(count));
    memset(visits, 0, sizeof(visits));
}

static void test_pair(unsigned layered) {
    reset_windows(2);
    assert(engine_prefill_group(input, START, 2 * CAPACITY) == 2 * CAPACITY);
    assert(staged == 2 && copies == 2 && !g_pf_pipeline && !pf_installed);
    assert(g_d_pf_h == primary && g_d_pf_ple_emb == ple && peer_pf[0] == peer);
    assert(!g_pf_B && !g_pf_start_pos);
    for (unsigned device = 0; device < 2; ++device) {
        assert(!active_pair[device]);
        assert(count[device] == 4);
        assert(order[device][1] == 4 * device + (layered ? 1 : 2));
    }
}

#ifdef PREFILL_WIDE
static void test_wide_grant(unsigned available) {
    reset_windows(WINDOWS);
    unsigned before = returns;
    unsigned limit = WINDOWS * CAPACITY;
    unsigned expected = available > limit ? limit : available;
    assert(prefill_consume(input, START, available) == expected);
    assert(returns == before + 1 && !borrowed[0] && !borrowed[1]);
    assert(window_start[3] + window_size[3] == expected);
    assert(window_size[0] == CAPACITY && window_size[1] == CAPACITY);
    assert(window_size[2] % 32 == 0 && window_size[3] >= 32);
    assert(staged == WINDOWS && copies == WINDOWS && !serial);
    assert(recorded == WINDOWS && waited == WINDOWS);
    assert(prefetched[0] == 1 && prefetched[1] == 1);
    for (unsigned d = 0; d < 2; ++d) {
        assert(!active_pair[d] && count[d] == 2 * WINDOWS);
        for (unsigned i = 0; i < count[d]; ++i)
            assert(order[d][i] == 2 * WINDOWS * d + i);
    }
    assert(g_d_pf_h == primary && peer_pf[0] == peer && g_d_pf_ple_emb == ple);
    assert(!g_pf_pipeline && !pf_installed && !g_pf_B && !g_pf_start_pos);
}

static void assert_pair_fallback(unsigned grant) {
    reset_windows(2);
    assert(prefill_consume(input, START, grant) == 2 * CAPACITY);
    assert(staged == 2 && !recorded && !waited && !serial);
}

static void test_rejected_loan_keeps_pair(void) {
    reject_loan = 1;
    assert_pair_fallback(WINDOWS * CAPACITY);
    reject_loan = 0;
}

static void test_thread_failure_returns_loan_before_serial_fallback(void) {
    reset_windows(WINDOWS);
    unsigned before = returns;
    reject_thread = 1;
    assert(prefill_consume(input, START, WINDOWS * CAPACITY) == CAPACITY);
    assert(returns == before + 1 && serial == 1 && !staged);
    reject_thread = 0;
}

static void test_no_fence_storage_keeps_pair(void) {
    release_handoff();
    assert_pair_fallback(WINDOWS * CAPACITY);
}
#endif

static void test_stage_copy_case(size_t dst_offset, size_t src_offset, size_t len) {
    const size_t guard = 64;
    size_t alloc = (guard + dst_offset + len + guard + 4095) & ~(size_t)4095;
    uint8_t *source = aligned_alloc(4096, (len + src_offset + 4095) & ~(size_t)4095);
    uint8_t *dst = aligned_alloc(4096, alloc);
    assert(source && dst);
    uint8_t *src = source + src_offset;
    for (size_t i = 0; i < len; ++i)
        src[i] = (uint8_t)((i * 131 + 17) ^ (i >> 8));
    memset(dst, 0xA5, alloc);
    prefill_yield_memcpy(dst + guard + dst_offset, src, len);
    assert(!memcmp(dst + guard + dst_offset, src, len));
    for (size_t i = 0; i < guard + dst_offset; ++i)
        assert(dst[i] == 0xA5);
    for (size_t i = guard + dst_offset + len; i < alloc; ++i)
        assert(dst[i] == 0xA5);
    free(source);
    free(dst);
}

static void test_stage_copy_bytes(void) {
    test_stage_copy_case(0, 0, 65535);
    test_stage_copy_case(0, 0, 65536);
    test_stage_copy_case(0, 3, 65536 + 131);
    test_stage_copy_case(32, 1, 65536 + 127);
    test_stage_copy_case(17, 0, 65536 + 37);
    test_stage_copy_case(0, 0, 2764800); /* full Flash Next Q4 expert */
}

int main(int argc, char **argv) {
    assert(argc == 2);
    alarm(10);
    descriptors[1][0] = descriptors[3][0] = 1;
    for (unsigned i = 0; i < WINDOWS * CAPACITY; ++i) input[i] = i + 10;
    for (unsigned d = 0; d < 2; ++d)
        for (unsigned i = 0; i < sizeof(stage_src[d]); ++i)
            stage_src[d][i] = (uint8_t)(d * 73 + i);
    test_stage_copy_bytes();
    test_safe_fallback();
    if (!strcmp(argv[1], "layered")) test_prompt_sized_grant();
    test_one_chunk();
    for (unsigned i = 0; i < 20; ++i) test_pair(!strcmp(argv[1], "layered"));
#ifdef PREFILL_WIDE
    test_wide_grant(4 * CAPACITY + 1);
    test_wide_grant(4 * CAPACITY - 256);
    test_wide_grant(3 * CAPACITY);
    test_wide_grant(2 * CAPACITY + 64);
    assert_pair_fallback(2 * CAPACITY + 63);
    test_no_fence_storage_keeps_pair();
    test_one_chunk();
    test_rejected_loan_keeps_pair();
    test_thread_failure_returns_loan_before_serial_fallback();
    test_wide_grant(4 * CAPACITY - 1);
#endif
    prefill_pair_release(0);
    prefill_pair_release(1);
    release_handoff();
    return 0;
}
