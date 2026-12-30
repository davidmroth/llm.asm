/* Perfect-route experiment. Only the decode thread touches the swapped LRU.
 * Each upload thread receives an immutable snapshot, including its own card's
 * staging ring. No production worker or speculative token path uses this. */
#define _POSIX_C_SOURCE 200809L
#include "expert_lookahead.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern uint32_t g_cfg_nlayers, g_cfg_nexp, g_cfg_topk, g_expert_cache_mode;
extern uint64_t g_local_slots, g_exp_bundle_bytes, split_layer;
extern int32_t *g_exp_key_to_slot;
extern void advance_cache_stamp(void);
extern unsigned lookahead_resolve(unsigned layer, unsigned id);

/* Driver API, like cuda_driver.asm; no CUDA toolkit needed to build. */
extern int cuCtxGetCurrent(void **context);
extern int cuCtxSetCurrent(void *context);
extern int cuStreamCreate(void **stream, unsigned flags);
extern int cuStreamSynchronize(void *stream);
extern int cuMemcpyHtoDAsync_v2(uintptr_t destination, const void *source,
                               size_t bytes, void *stream);

enum { MAX_LAYERS = 64, MAX_TOPK = 32, MAX_INPUTS = 4096, HOST_CACHED = 1,
       MAX_TILES = GROUP_WIDTH * MAX_TOPK };
struct transfer {
    const unsigned char *bundle;
    unsigned slot;
};

struct card_job {
    void *context, *stream;
    unsigned char *ring;
    size_t bundle_bytes, strides[EXPERT_PLANES];
    uintptr_t planes[EXPERT_PLANES];
    unsigned capacity, count;
    struct transfer transfers[MAX_LAYERS / 2 * MAX_TILES];
    pthread_t thread;
    int running;
};

/* One CLI session, one trace. The recording is frozen before timing. */
static struct {
    enum replay_mode mode;
    unsigned inputs, groups, width, layers, topk, experts, routes, halves, row;
    unsigned exact_trace;
    int active, recorded, recording, advance, reference;
    uint32_t predictions[MAX_INPUTS];
    unsigned prediction_count;
    uint16_t counts[MAX_INPUTS][MAX_LAYERS];
    uint32_t ids[(MAX_INPUTS + GROUP_WIDTH - 1) * MAX_LAYERS * MAX_TOPK];
    uint32_t slots[MAX_LAYERS][MAX_TILES];
    struct card_job cards[2], *planning;
} replay;

uint64_t lookahead_staged;
uint32_t lookahead_exact;

static _Noreturn void fail(const char *reason, unsigned detail)
{
    dprintf(STDERR_FILENO, "Expert lookahead: %s (%u)\n", reason, detail);
    _exit(1); /* Never continue with an incomplete or unverified cache. */
}

static void check(int status, const char *operation)
{
    if (status)
        fail(operation, status);
}

static void upload_bundle(const struct card_job *job, unsigned index)
{
    const struct transfer *copy = &job->transfers[index];
    unsigned char *pinned = job->ring + (index % job->capacity) * job->bundle_bytes;
    memcpy(pinned, copy->bundle, job->bundle_bytes);
    for (unsigned plane = 0; plane < EXPERT_PLANES; ++plane) {
        size_t bytes = job->strides[plane];
        uintptr_t destination = job->planes[plane] + copy->slot * bytes;
        check(cuMemcpyHtoDAsync_v2(destination, pinned, bytes, job->stream), "upload");
        pinned += bytes;
    }
}

static void *upload_card(void *arg)
{
    const struct card_job *job = arg;
    check(cuCtxSetCurrent(job->context), "select upload context");
    for (unsigned index = 0; index < job->count; ++index) {
        upload_bundle(job, index);
        if ((index + 1) % job->capacity == 0 || index + 1 == job->count)
            check(cuStreamSynchronize(job->stream), "retire staging ring");
    }
    return NULL;
}

static void join_card(struct card_job *job)
{
    if (job->running) {
        check(pthread_join(job->thread, NULL), "join upload");
        job->running = 0;
    }
}

static void configure_trace(unsigned inputs, unsigned width)
{
    if (replay.recording) {
        replay.inputs = inputs;
        replay.exact_trace = lookahead_exact;
        replay.width = width;
        replay.groups = (inputs + width - 1) / width;
        replay.layers = g_cfg_nlayers;
        replay.topk = g_cfg_topk;
        replay.experts = g_cfg_nexp;
        replay.recorded = 0;
        replay.prediction_count = 0;
    } else if (!replay.recorded || inputs != replay.inputs || width != replay.width ||
               replay.exact_trace != lookahead_exact ||
               replay.layers != g_cfg_nlayers || replay.topk != g_cfg_topk ||
               replay.experts != g_cfg_nexp) {
        fail("no matching trace", inputs);
    }
}

unsigned lookahead_begin(unsigned mode, unsigned inputs)
{
    if (replay.active || replay.reference || mode > EXACT_ADVANCE || !inputs || inputs > MAX_INPUTS)
        fail("invalid replay", inputs);
    if (g_expert_cache_mode != HOST_CACHED || !split_layer ||
        g_cfg_nlayers > MAX_LAYERS || split_layer * 2 != g_cfg_nlayers ||
        !g_cfg_topk || g_cfg_topk > MAX_TOPK || g_cfg_nexp < g_cfg_topk)
        fail("requires equal dual GPU host-cached Q4 partitions", g_cfg_nlayers);
    replay.mode = mode;
    lookahead_staged = 0;
    /* Grouped verification must keep serial Q4 kernels. Batched prefill
     * reductions disagree with split-K decode even after FP32-Q and
     * --reference-prefill. Exact modes already used this path. */
    lookahead_exact = mode >= RECORD_GROUPS;
    /* An ordinary serial run must not consume or replace the grouped trace. */
    replay.reference = mode == SERIAL_REFERENCE;
    if (replay.reference)
        return 0;
    replay.recording = mode == RECORD_ROUTES || mode == RECORD_GROUPS || mode == RECORD_EXACT;
    replay.advance = mode == ADVANCE_UPLOAD || mode == GROUP_ADVANCE || mode == EXACT_ADVANCE;
    unsigned width = mode >= RECORD_GROUPS ? GROUP_WIDTH : 1;
    configure_trace(inputs, width);
    replay.routes = replay.halves = replay.row = 0;
    replay.active = 1;
    return width == 1 ? 0 : width;
}

/* Reserve by input rows, not by the number of distinct experts. This bounds
 * trace memory even when every token takes a different route. */
static uint32_t *route_ids(unsigned group, unsigned layer)
{
    return replay.ids + (group * replay.layers + layer) * replay.width * replay.topk;
}

static void verify_slots(unsigned group, unsigned layer)
{
    const uint32_t *ids = route_ids(group, layer);
    for (unsigned k = 0; k < replay.counts[group][layer]; ++k) {
        unsigned key = layer * replay.experts + ids[k];
        unsigned slot = replay.slots[layer][k];
        if (slot >= g_local_slots || g_exp_key_to_slot[key] != (int32_t)slot)
            fail("planned slot evicted before use, key", key);
    }
}

static unsigned group_rows(unsigned group)
{
    unsigned remaining = replay.inputs - group * replay.width;
    return remaining < replay.width ? remaining : replay.width;
}

static int consume_route(unsigned layer, const uint32_t *ids, unsigned count, uint32_t *slots)
{
    unsigned group = replay.routes / replay.layers;
    if (group >= replay.groups || layer != replay.routes % replay.layers ||
        replay.halves != replay.routes / split_layer)
        fail("unexpected route order at layer", layer);
    unsigned rows = lookahead_exact ? group_rows(group) : 1;
    unsigned offset = replay.row * count;
    uint32_t *trace = route_ids(group, layer) + offset;
    size_t bytes = count * sizeof(*ids);
    if (replay.recording) {
        for (unsigned k = 0; k < count; ++k)
            if (ids[k] >= replay.experts)
                fail("out-of-range expert", ids[k]);
        replay.counts[group][layer] = rows * count;
        memcpy(trace, ids, bytes);
    } else if (rows * count != replay.counts[group][layer] || memcmp(trace, ids, bytes)) {
        fail("route differed at input", group * replay.width + replay.row);
    }
    if (++replay.row == rows) {
        replay.row = 0;
        ++replay.routes;
    }
    /* Charge both cold halves to the first group; never preload off-clock. */
    if (!replay.advance || !group)
        return 0;
    if (!offset) {
        join_card(&replay.cards[layer / split_layer]);
        verify_slots(group, layer);
    }
    if (slots)
        memcpy(slots, replay.slots[layer] + offset, bytes);
    return 1;
}

int lookahead_route(unsigned layer, const uint32_t *ids, uint32_t *slots)
{
    if (!replay.active)
        return 0;
    if (replay.width != 1 && !lookahead_exact)
        fail("serial route during grouped pass", layer);
    return consume_route(layer, ids, replay.topk, slots);
}

int lookahead_group_route(unsigned layer, unsigned rows, const struct expert_tile *tiles,
                          unsigned count)
{
    if (!replay.active)
        return 0;
    unsigned group = replay.routes / replay.layers;
    if (lookahead_exact || replay.width != GROUP_WIDTH || !rows || rows != group_rows(group) ||
        !count || count > rows * replay.topk)
        fail("invalid grouped route dimensions", rows);
    uint32_t ids[MAX_TILES];
    unsigned next = 0;
    for (unsigned i = 0; i < count; ++i) {
        const struct expert_tile *tile = &tiles[i];
        if (tile->start != next || tile->end <= next || tile->end - next > rows ||
            (i && tile->expert <= ids[i-1]))
            fail("invalid grouped tile", i);
        next = tile->end;
        ids[i] = tile->expert;
    }
    if (next != rows * replay.topk)
        fail("incomplete grouped routes", next);
    return consume_route(layer, ids, count, NULL);
}

void lookahead_check_predictions(const uint32_t *predictions, unsigned inputs)
{
    if (replay.mode < RECORD_GROUPS)
        return;
    if (replay.active || inputs != replay.inputs)
        fail("incomplete grouped predictions", inputs);
    if (replay.recording) {
        memcpy(replay.predictions, predictions, inputs * sizeof(*predictions));
        replay.prediction_count = inputs;
        return;
    }
    if (replay.prediction_count != inputs)
        fail("missing grouped reference", inputs);
    for (unsigned i = 0; i < inputs; ++i)
        if (replay.predictions[i] != predictions[i])
            fail("grouped prediction changed at input", i);
}

void lookahead_defer(unsigned slot, const void *bundle)
{
    struct card_job *job = replay.planning;
    if (!job || job->count >= split_layer * replay.topk * replay.width ||
        slot >= g_local_slots || !bundle)
        fail("invalid deferred slot", slot);
    job->transfers[job->count++] = (struct transfer){bundle, slot};
}

static void plan_layer(unsigned group, unsigned layer)
{
    const uint32_t *ids = route_ids(group, layer);
    unsigned count = replay.counts[group][layer];
    advance_cache_stamp();
    /* Mirror expert_cache_prefer_resident: protect all resident keys before
     * admitting misses. Serial decode instead resolves in router order. */
    unsigned deferred[MAX_TILES], misses = 0;
    for (unsigned k = 0; k < count; ++k) {
        if (lookahead_exact && k && !(k % replay.topk))
            advance_cache_stamp();
        if (!lookahead_exact && replay.width > 1 &&
            g_exp_key_to_slot[layer * replay.experts + ids[k]] < 0)
            deferred[misses++] = k;
        else
            replay.slots[layer][k] = lookahead_resolve(layer, ids[k]);
    }
    for (unsigned i = 0; i < misses; ++i) {
        unsigned k = deferred[i];
        replay.slots[layer][k] = lookahead_resolve(layer, ids[k]);
    }
}

static void plan_half(struct card_job *job, unsigned group, unsigned first)
{
    job->count = 0;
    replay.planning = job;
    for (unsigned layer = first; layer < first + split_layer; ++layer)
        plan_layer(group, layer);
    replay.planning = NULL;
    /* An undersized cache must never schedule two experts into one slot. */
    for (unsigned layer = first; layer < first + split_layer; ++layer)
        verify_slots(group, layer);
}

static void snapshot_card(struct card_job *job, void *ring, unsigned capacity,
                          const uintptr_t *planes, const size_t *strides)
{
    if (!ring || !capacity || job->running || g_local_slots < split_layer * replay.topk)
        fail("unavailable staging ring or insufficient slots", capacity);
    job->ring = ring;
    job->capacity = capacity;
    job->bundle_bytes = g_exp_bundle_bytes;
    size_t remaining = job->bundle_bytes;
    for (unsigned plane = 0; plane < EXPERT_PLANES; ++plane) {
        if (!planes[plane] || !strides[plane] || strides[plane] > remaining)
            fail("invalid expert plane", plane);
        remaining -= strides[plane];
        job->planes[plane] = planes[plane];
        job->strides[plane] = strides[plane];
    }
    if (remaining)
        fail("incomplete expert bundle", remaining);
    if (!job->stream) {
        check(cuCtxGetCurrent(&job->context), "capture context");
        check(cuStreamCreate(&job->stream, 1), "create nonblocking stream");
    }
}

void lookahead_dispatch(void *ring, unsigned capacity, const uintptr_t *planes,
                        const size_t *strides)
{
    if (!replay.active)
        return;
    if (replay.row || replay.routes != (replay.halves + 1) * split_layer)
        fail("incomplete half at switch", replay.routes);
    unsigned card = replay.halves % 2;
    unsigned next_group = replay.halves / 2 + 1;
    ++replay.halves;
    struct card_job *job = &replay.cards[card];
    if (replay.recording) {
        snapshot_card(job, ring, capacity, planes, strides);
        return;
    }
    if (!replay.advance || next_group >= replay.groups)
        return;
    snapshot_card(job, ring, capacity, planes, strides);
    plan_half(job, next_group, card * split_layer);
    if (job->count) {
        check(pthread_create(&job->thread, NULL, upload_card, job), "start upload");
        job->running = 1;
        lookahead_staged += job->count;
    }
}

void lookahead_finish(void)
{
    if (replay.reference) {
        replay.reference = 0;
        return;
    }
    join_card(&replay.cards[0]);
    join_card(&replay.cards[1]);
    if (!replay.active || replay.routes != replay.groups * replay.layers ||
        replay.halves != replay.groups * 2)
        fail("incomplete route trace", replay.routes);
    replay.recorded = 1;
    replay.active = 0;
}
