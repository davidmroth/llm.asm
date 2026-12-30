/* Exercise the real trace, job threads, joins and fail-closed checks with
 * deferred CUDA copies and a deterministic cache boundary. */
#include "expert_lookahead.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

uint32_t g_cfg_nlayers = 4, g_cfg_nexp = 4, g_cfg_topk = 2, g_expert_cache_mode = 1;
uint64_t g_local_slots = 4, g_exp_bundle_bytes = 10, split_layer = 2;
static int32_t map[16];
int32_t *g_exp_key_to_slot = map;
static unsigned char weights[16][10];
static const size_t sizes[] = {1, 2, 3, 4};
static unsigned current, stamps;
static int evict_first_slot;
static int upload_status;
static _Thread_local void *context;
static struct device {
    unsigned char ring[10], planes[4][32];
    struct { void *dst; const void *src; size_t bytes; } pending[4];
    unsigned copies, syncs;
} devices[2];

void advance_cache_stamp(void) { ++stamps; }

unsigned lookahead_resolve(unsigned layer, unsigned id)
{
    unsigned key = layer * 4 + id;
    unsigned slot = (layer % 2) * (g_local_slots / 2) + (g_local_slots == 4 ? (id != 0) : id);
    assert(current == layer / 2);
    map[key] = slot;
    if (evict_first_slot && layer == 1)
        map[0] = -1;
    if (id)
        lookahead_defer(slot, weights[key]);
    return slot;
}

int cuCtxGetCurrent(void **out) { *out = &devices[current]; return 0; }
int cuCtxSetCurrent(void *card) { context = card; return 0; }
int cuStreamCreate(void **out, unsigned flags)
{
    assert(flags == 1);
    *out = &devices[current];
    return 0;
}

int cuMemcpyHtoDAsync_v2(uintptr_t dst, const void *src, size_t bytes, void *stream)
{
    struct device *card = stream;
    assert(card == context && card->copies < 4);
    if (upload_status)
        return upload_status;
    card->pending[card->copies].dst = (void *)dst;
    card->pending[card->copies].src = src;
    card->pending[card->copies++].bytes = bytes;
    return 0;
}

int cuStreamSynchronize(void *stream)
{
    struct device *card = stream;
    assert(card == context && card->copies == 4);
    for (unsigned i = 0; i < card->copies; ++i)
        memcpy(card->pending[i].dst, card->pending[i].src, card->pending[i].bytes);
    card->copies = 0;
    ++card->syncs;
    return 0;
}

static void release_card(void)
{
    uintptr_t planes[4];
    for (unsigned i = 0; i < 4; ++i)
        planes[i] = (uintptr_t)devices[current].planes[i];
    lookahead_dispatch(devices[current].ring, 1, planes, sizes);
}

static void check_planes(unsigned layer, unsigned id, unsigned slot)
{
    const unsigned char *expected = weights[layer * 4 + id];
    for (unsigned i = 0; i < 4; ++i) {
        unsigned char *actual = devices[current].planes[i] + slot * sizes[i];
        assert(!memcmp(actual, expected, sizes[i]));
        expected += sizes[i];
    }
}

static void run_pass(enum replay_mode mode)
{
    lookahead_begin(mode, 3);
    for (unsigned input = 0; input < 3; ++input) {
        for (unsigned layer = 0; layer < 4; ++layer) {
            current = layer / 2;
            uint32_t ids[] = {0, input + 1}, slots[2];
            int early = lookahead_route(layer, ids, slots);
            assert(early == (input > 0 && mode == ADVANCE_UPLOAD));
            if (early) {
                assert(slots[0] == layer % 2 * 2 && slots[1] == slots[0] + 1);
                check_planes(layer, ids[1], slots[1]);
            }
            if (layer % 2)
                release_card();
        }
    }
    lookahead_finish();
}

static void test_staging_keeps_planes_and_cards_separate(void)
{
    run_pass(RECORD_ROUTES);
    run_pass(ADVANCE_UPLOAD);
    assert(lookahead_staged == 8 && stamps == 8);
    assert(devices[0].syncs == 4 && devices[1].syncs == 4);
    assert(!lookahead_route(0, NULL, NULL));
    lookahead_dispatch(NULL, 0, NULL, NULL);
}

static void test_serial_control_never_defers_uploads(void)
{
    unsigned before = stamps;
    run_pass(RECORD_ROUTES);
    run_pass(SERIAL_CONTROL);
    assert(!lookahead_staged && stamps == before);
}

static void wrong_route(void)
{
    lookahead_begin(ADVANCE_UPLOAD, 3);
    lookahead_route(0, (uint32_t[]){1, 0}, NULL);
}

static void incomplete_trace(void)
{
    lookahead_begin(RECORD_ROUTES, 3);
    lookahead_finish();
}

static void undersized_cache(void)
{
    g_local_slots = 3;
    run_pass(RECORD_ROUTES);
}

static void wrong_length(void) { lookahead_begin(ADVANCE_UPLOAD, 4); }

static void invalid_expert(void)
{
    lookahead_begin(RECORD_ROUTES, 3);
    lookahead_route(0, (uint32_t[]){0, 4}, NULL);
}

static void evicted_slot(void)
{
    evict_first_slot = 1;
    run_pass(ADVANCE_UPLOAD);
}

static void driver_failure(void)
{
    upload_status = 700;
    run_pass(ADVANCE_UPLOAD);
}

static void test_no_early_uploads_for_single_input(void)
{
    for (unsigned mode = RECORD_ROUTES; mode >= ADVANCE_UPLOAD; --mode) {
        lookahead_begin(mode, 1);
        for (unsigned layer = 0; layer < 4; ++layer) {
            current = layer / 2;
            assert(!lookahead_route(layer, (uint32_t[]){0, 1}, NULL));
            if (layer % 2)
                release_card();
        }
        lookahead_finish();
        assert(!lookahead_staged);
    }
}

static const struct expert_tile full_group[] = {{0,0,6,0}, {1,6,13,0}, {3,13,18,0}};
static const struct expert_tile tail_group[] = {{0,0,1,0}, {2,1,2,0}};

static void run_grouped_pass(enum replay_mode mode, unsigned last_prediction)
{
    uint32_t predictions[19] = {0};
    predictions[18] = last_prediction;
    assert(lookahead_begin(mode, 19) == GROUP_WIDTH);
    assert(lookahead_exact);
    for (unsigned group = 0; group < 3; ++group) {
        unsigned rows = group == 2 ? 1 : GROUP_WIDTH;
        for (unsigned layer = 0; layer < 4; ++layer) {
            current = layer / 2;
            for (unsigned row = 0; row < rows; ++row) {
                uint32_t ids[] = {0, 1 + row % 3}, slots[2];
                int early = lookahead_route(layer, ids, slots);
                assert(early == (mode == GROUP_ADVANCE && group > 0));
                if (early) {
                    assert(slots[0] == layer % 2 * 4);
                    assert(slots[1] == slots[0] + ids[1]);
                    check_planes(layer, ids[1], slots[1]);
                }
            }
            if (layer % 2)
                release_card();
        }
    }
    lookahead_finish();
    lookahead_check_predictions(predictions, 19);
}

static void test_grouped_trace_survives_serial_control_and_stages_partial_tail(void)
{
    g_local_slots = 8;
    run_grouped_pass(RECORD_GROUPS, 264);
    assert(!lookahead_begin(SERIAL_REFERENCE, 19));
    assert(!lookahead_route(0, NULL, NULL));
    lookahead_finish();
    run_grouped_pass(GROUP_CONTROL, 264);
    assert(!lookahead_staged);
    unsigned before = stamps;
    run_grouped_pass(GROUP_ADVANCE, 264);
    assert(stamps == before + 40 && lookahead_staged == 40);
}

static void begin_batched_group_routes(enum replay_mode mode, unsigned inputs)
{
    assert(lookahead_begin(mode, inputs) == GROUP_WIDTH);
    /* Grouped verification now records serial rows. Keep the batched
     * prefill recorder fail-closed and covered by these tile checks. */
    lookahead_exact = 0;
}

static void record_batched_group_trace(void)
{
    begin_batched_group_routes(RECORD_GROUPS, 19);
    for (unsigned group = 0; group < 3; ++group) {
        const struct expert_tile *tiles = group == 2 ? tail_group : full_group;
        unsigned rows = group == 2 ? 1 : 9, count = group == 2 ? 2 : 3;
        for (unsigned layer = 0; layer < 4; ++layer) {
            current = layer / 2;
            assert(!lookahead_group_route(layer, rows, tiles, count));
            if (layer % 2)
                release_card();
        }
    }
    lookahead_finish();
}

static void changed_prediction(void) { run_grouped_pass(GROUP_ADVANCE, 6379); }

static void run_exact_pass(enum replay_mode mode)
{
    assert(lookahead_begin(mode, 11) == GROUP_WIDTH);
    assert(lookahead_exact);
    for (unsigned group = 0; group < 2; ++group) {
        unsigned rows = group ? 2 : GROUP_WIDTH;
        for (unsigned layer = 0; layer < 4; ++layer) {
            current = layer / 2;
            for (unsigned row = 0; row < rows; ++row) {
                uint32_t ids[] = {0, 1 + row % 3}, slots[2];
                int early = lookahead_route(layer, ids, slots);
                assert(early == (group && mode == EXACT_ADVANCE));
                if (early) {
                    assert(slots[0] == layer % 2 * 4);
                    assert(slots[1] == slots[0] + ids[1]);
                    check_planes(layer, ids[1], slots[1]);
                }
            }
            if (layer % 2)
                release_card();
        }
    }
    lookahead_finish();
    lookahead_check_predictions((uint32_t[11]){264}, 11);
}

static void test_exact_groups_keep_row_order_and_distinct_tail_positions(void)
{
    g_local_slots = 8;
    run_exact_pass(RECORD_EXACT);
    run_exact_pass(EXACT_CONTROL);
    unsigned before = stamps;
    run_exact_pass(EXACT_ADVANCE);
    assert(stamps == before + 8 && lookahead_staged == 8);
}

static void wrong_layout(void) { lookahead_begin(GROUP_CONTROL, 12); }

static void grouped_rejects_batched_routes(void)
{
    lookahead_begin(GROUP_CONTROL, 19);
    lookahead_group_route(0, 9, full_group, 3);
}

static void repeated_exact_row(void)
{
    uint32_t ids[] = {0, 1}, slots[2];
    lookahead_begin(EXACT_CONTROL, 11);
    lookahead_route(0, ids, slots);
    lookahead_route(0, ids, slots);
}

static void switch_inside_exact_layer(void)
{
    uint32_t ids[] = {0, 1}, slots[2];
    lookahead_begin(EXACT_ADVANCE, 11);
    lookahead_route(0, ids, slots);
    lookahead_dispatch(NULL, 0, NULL, NULL);
}

static void truncated_group(void)
{
    begin_batched_group_routes(GROUP_ADVANCE, 19);
    lookahead_group_route(0, 1, tail_group, 2);
}

static void missing_tile(void)
{
    begin_batched_group_routes(GROUP_CONTROL, 19);
    lookahead_group_route(0, 9, full_group, 2);
}

static void duplicate_expert(void)
{
    const struct expert_tile duplicate[] = {{1,0,9,0}, {1,9,18,0}};
    begin_batched_group_routes(GROUP_CONTROL, 19);
    lookahead_group_route(0, 9, duplicate, 2);
}

static void changed_expert(void)
{
    const struct expert_tile changed[] = {{0,0,6,0}, {1,6,13,0}, {2,13,18,0}};
    record_batched_group_trace();
    begin_batched_group_routes(GROUP_ADVANCE, 19);
    lookahead_group_route(0, 9, changed, 3);
}

static void expect_rejection(void (*exercise)(void), const char *reason)
{
    int channel[2], status;
    assert(pipe(channel) == 0);
    pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        close(channel[0]);
        assert(dup2(channel[1], STDERR_FILENO) >= 0);
        exercise();
        _exit(0);
    }
    close(channel[1]);
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 1);
    char message[256] = {0};
    assert(read(channel[0], message, sizeof(message)-1) > 0);
    assert(!strcmp(message, reason));
    close(channel[0]);
}

int main(void)
{
    for (unsigned key = 0; key < 16; ++key)
        for (unsigned byte = 0; byte < 10; ++byte)
            weights[key][byte] = 1 + key * 10 + byte;
    test_serial_control_never_defers_uploads();
    test_staging_keeps_planes_and_cards_separate();
    expect_rejection(wrong_route, "Expert lookahead: route differed at input (0)\n");
    expect_rejection(incomplete_trace, "Expert lookahead: incomplete route trace (0)\n");
    expect_rejection(undersized_cache, "Expert lookahead: unavailable staging ring or insufficient slots (1)\n");
    expect_rejection(wrong_length, "Expert lookahead: no matching trace (4)\n");
    expect_rejection(invalid_expert, "Expert lookahead: out-of-range expert (4)\n");
    expect_rejection(evicted_slot, "Expert lookahead: planned slot evicted before use, key (0)\n");
    expect_rejection(driver_failure, "Expert lookahead: upload (700)\n");
    test_no_early_uploads_for_single_input();
    test_grouped_trace_survives_serial_control_and_stages_partial_tail();
    expect_rejection(changed_prediction, "Expert lookahead: grouped prediction changed at input (18)\n");
    expect_rejection(grouped_rejects_batched_routes, "Expert lookahead: invalid grouped route dimensions (9)\n");
    expect_rejection(truncated_group, "Expert lookahead: invalid grouped route dimensions (1)\n");
    expect_rejection(missing_tile, "Expert lookahead: incomplete grouped routes (13)\n");
    expect_rejection(duplicate_expert, "Expert lookahead: invalid grouped tile (1)\n");
    expect_rejection(changed_expert, "Expert lookahead: route differed at input (0)\n");
    test_exact_groups_keep_row_order_and_distinct_tail_positions();
    expect_rejection(wrong_layout, "Expert lookahead: no matching trace (12)\n");
    expect_rejection(repeated_exact_row, "Expert lookahead: route differed at input (1)\n");
    expect_rejection(switch_inside_exact_layer, "Expert lookahead: incomplete half at switch (0)\n");
    puts("Expert lookahead: serial grouped routes, predictions, partial groups and DMA OK");
}
