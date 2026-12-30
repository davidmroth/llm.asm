/* Run the actual split, context handoff and merge. Hold weight DMA open
 * until the merge so a shared/overwritten pinned source fails the test. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { MAX_ROUTES = 32, HIDDEN = 64, HALF = 24 };
typedef struct {
    uint32_t ids[MAX_ROUTES], slots[MAX_ROUTES];
    float weights[MAX_ROUTES], output[HIDDEN];
    uint8_t q[HIDDEN], meta[HIDDEN / 4], dma[4096];
    const float *pending_weights;
    unsigned count, layers, recorded, launched;
} Card;

static Card cards[2];
static unsigned owner, host_fences, waits, adds, switches;
static uint32_t layer;
uint32_t g_cfg_hidden = HIDDEN, g_cfg_nlayers = HALF * 2, g_cfg_topk;
uint32_t split_layer = HALF, pf_installed, g_exp_local_layers;
uint8_t g_engine_rt, peer_rt, moe_parallel;
void *g_d_xq, *g_d_xmeta, *g_d_y, *g_d_exp_ids, *g_d_exp_w, *g_exp_dma_base;
Card *g_stream;

extern void decode_pair_init(void), decode_pair_merge(void), decode_pair_reset_routes(void);
extern void decode_pair_moe(const void *, unsigned);
extern uint64_t pair_route_gpu0, pair_route_gpu1;

static void install(unsigned gpu) {
    pf_installed = gpu;
    g_stream = &cards[gpu];
    g_exp_local_layers = g_stream->layers;
    g_exp_dma_base = g_stream->dma;
    g_d_exp_ids = g_stream->ids;
    g_d_exp_w = g_stream->weights;
    g_d_xq = g_stream->q;
    g_d_xmeta = g_stream->meta;
    g_d_y = g_stream->output;
}

void test_switch(void *context, unsigned misalignment) {
    assert(!misalignment);
    assert(context == (pf_installed ? &g_engine_rt : &peer_rt));
    install(1 - pf_installed);
    ++switches;
}

void cuda_check_or_die(int status, const char *op) { assert(!status && op); }
void moe_collect(void) { assert(!g_stream->launched); }
void expert_cache_arm_pair_layers(void) {
    g_exp_local_layers = g_stream->layers = g_cfg_nlayers;
}

void cuda_dtoh_async(void *dst, const void *src, size_t size, Card *stream) {
    assert(stream == &cards[owner] && !host_fences);
    memcpy(dst, src, size);
}
void cuda_stream_sync(Card *stream) {
    assert(stream == &cards[owner]);
    assert(!host_fences);
    ++host_fences;
}
void cuda_htod_async(void *dst, const float *src, size_t size, Card *stream) {
    assert(host_fences == 1 && stream == g_stream && dst == stream->weights);
    assert(!stream->pending_weights);
    stream->pending_weights = src;
    stream->count = size / sizeof(float);
}
int cuMemcpyDtoDAsync_v2(void *dst, const void *src, size_t size, Card *stream) {
    assert(stream == g_stream && stream != &cards[owner]);
    assert(src == cards[owner].q || src == cards[owner].meta);
    assert(size == (src == cards[owner].q ? HIDDEN : HIDDEN / 4));
    memcpy(dst, src, size);
    return 0;
}
void cuda_memset_zero_async(void *dst, size_t size, Card *stream) {
    assert(stream == &cards[owner] && size == sizeof(stream->output));
    memset(dst, 0, size);
}

uint32_t *expert_cache_prepare_host_ids(const void *desc, unsigned index,
                                        const uint32_t *ids, unsigned count) {
    assert(desc == &layer && index == layer && g_exp_local_layers == 2 * HALF);
    assert(count && count == g_stream->count);
    memcpy(g_stream->slots, ids, count * sizeof(*ids));
    return g_stream->slots;
}

void test_launch(unsigned count, const uint32_t *slots, unsigned index) {
    assert(index == layer && count == g_stream->count && slots == g_stream->slots);
    assert(!memcmp(g_d_xq, cards[owner].q, HIDDEN));
    assert(!memcmp(g_d_xmeta, cards[owner].meta, HIDDEN / 4));
    if (pf_installed != owner && count < g_cfg_topk) assert(cards[owner].launched);
    g_stream->launched = 1;
    g_stream->output[0] = (float)count;
}

int cuEventCreate(Card **event, unsigned flags) {
    assert(flags == 2);
    *event = g_stream;
    return 0;
}
int cuEventRecord(Card *event, Card *stream) {
    assert(event == g_stream && stream == event && event->launched);
    assert(stream != &cards[owner] && !event->recorded);
    event->recorded = 1;
    return 0;
}
int cuStreamWaitEvent(Card *stream, Card *event, unsigned flags) {
    assert(stream == &cards[owner] && stream == g_stream && !flags);
    assert(event == &cards[1 - owner] && event->recorded);
    event->recorded = 0;
    ++waits;
    return 0;
}
void run_vec_add(float *dst, const float *src, unsigned size) {
    assert(waits == 1 && dst == cards[owner].output && size == HIDDEN);
    assert(src == cards[1 - owner].output);
    dst[0] += src[0];
    ++adds;
}

static void verify_card(unsigned gpu, const uint32_t *ids) {
    Card *card = &cards[gpu];
    unsigned expected = 0;
    for (unsigned i = 0; i < g_cfg_topk; ++i) {
        if ((ids[i] & 1) != gpu) continue;
        assert(card->pending_weights && expected < card->count);
        assert(card->slots[expected] == ids[i]);
        assert(card->pending_weights[expected] == (float)(i + 1));
        ++expected;
    }
    assert(card->count == expected && card->launched == !!expected);
    assert((gpu ? pair_route_gpu1 : pair_route_gpu0) == expected);
    card->pending_weights = NULL;
    card->count = card->launched = 0;
}

static void run_layer(unsigned index, const uint32_t *ids, unsigned count) {
    owner = index >= HALF;
    layer = index;
    install(owner);
    g_cfg_topk = count;
    host_fences = waits = adds = switches = 0;
    decode_pair_reset_routes();
    memcpy(g_d_exp_ids, ids, count * sizeof(*ids));
    for (unsigned i = 0; i < count; ++i) g_stream->weights[i] = (float)(i + 1);
    memset(g_d_xq, index + 1, HIDDEN);
    memset(g_d_xmeta, index + 10, HIDDEN / 4);
    g_stream->output[0] = -1;
    decode_pair_moe(&layer, index);
    assert(pf_installed == owner && host_fences == 1 && !waits && moe_parallel);
    unsigned helper = !!cards[1 - owner].count;
    assert(switches == 2 * helper);
    decode_pair_merge();
    decode_pair_merge(); /* no stale event or second addition */
    assert(waits == helper && adds == helper);
    assert(g_stream->output[0] == (float)count);
    verify_card(0, ids);
    verify_card(1, ids);
}

static void test_mixed_routes_on_both_sides_of_split(void) {
    const uint32_t ids[] = {4, 7, 2, 9, 6, 1, 3, 5, 11, 8};
    run_layer(23, ids, 10);
    run_layer(24, ids, 10);
}
static void test_one_sided_routes_skip_empty_card_and_stale_results(void) {
    const uint32_t odd[] = {1, 3, 5, 7}, even[] = {0, 2, 4, 6};
    run_layer(0, odd, 4);
    run_layer(1, even, 4);
    run_layer(46, even, 4);
    run_layer(47, odd, 4);
}
static void test_full_route_header_preserves_weights(void) {
    uint32_t ids[MAX_ROUTES];
    for (unsigned i = 0; i < MAX_ROUTES; ++i) ids[i] = i;
    run_layer(2, ids, MAX_ROUTES);
}
int main(void) {
    install(0);
    decode_pair_init();
    assert(!pf_installed);
    test_mixed_routes_on_both_sides_of_split();
    test_one_sided_routes_skip_empty_card_and_stale_results();
    test_full_route_header_preserves_weights();
    puts("paired decode: both directions, one-sided routes, DMA lifetime and event ordering passed");
}
