#include "prefill_router.h"

#include <string.h>

#define REF_NAME(id, name, count) name,
#define REF_ARGS(id, name, count) count,
#define FAST_NAME(id, name) name,
static const char *const reference_names[PF_COUNT] = {PREFILL_REFERENCE_KERNELS(REF_NAME)};
static const uint32_t reference_args[PF_COUNT] = {PREFILL_REFERENCE_KERNELS(REF_ARGS)};
static const char *const fast_names[PF_FAST_COUNT + 1] = {PREFILL_FAST_KERNELS(FAST_NAME) NULL};

/* A rule rewrites `launch` in place and returns true, or declines. */
typedef struct RewriteRule {
    enum PrefillReference kind;
    uint32_t feature;
    bool (*rewrite)(const PrefillRouter *router, KernelLaunch *launch);
} RewriteRule;

/* Tile shapes fixed by the generators in kernels/gen/prefill_*.py. */
enum {
    SCORE_TILE = 16, NARROW_ROWS = 4, NARROW_TOKENS = 4,
    PROJECT_TILE = 64, GATE_UP_ROWS = 64, DOWN_ROWS = 128, STAGE_BLOCKS = 4, SHORT_STAGE_BLOCKS = 2,
    CONV_THREADS = 128, CONV_SPAN = 64,
    INDEX_HEADS = 4, INDEX_DIM = 128, ROPE_DIM = 64, SELECT_BLOCKS = 64, SELECT_WARPS = 8,
    HEADS = 24, KV_HEADS = 2, HEAD_DIM = 256
};

static uint32_t arg(const KernelLaunch *l, int i) { return (uint32_t)l->args[i]; }
static uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static bool multiple_of(uint32_t value, uint32_t unit) { return value && value % unit == 0; }
static bool aligned(uint64_t address, uint32_t bytes) { return (address & (bytes - 1)) == 0; }

static bool use(const PrefillRouter *router, KernelLaunch *l, enum PrefillFast kind, uint32_t gx,
                uint32_t gy, uint32_t bx, uint32_t by)
{
    l->function = router->fast[kind];
    l->name = fast_names[kind];
    l->grid[0] = gx, l->grid[1] = gy, l->grid[2] = 1;
    l->block[0] = bx, l->block[1] = by, l->block[2] = 1;
    return true;
}

static bool rewrite_scores(const PrefillRouter *router, KernelLaunch *l)
{
    uint32_t rows = arg(l, 3), tokens = arg(l, 4), columns = arg(l, 5);
    if (l->args[6] || !rows || !tokens || !multiple_of(columns, 256))
        return false;
    if (rows > NARROW_ROWS)
        return use(router, l, PF_FAST_SCORES, ceil_div(rows, SCORE_TILE), ceil_div(tokens, SCORE_TILE), 32, 8);
    /* A single row only streams its input, which the reference already does well. */
    if (rows == 1)
        return false;
    return use(router, l, PF_FAST_SCORES_NARROW, 1, ceil_div(tokens, NARROW_TOKENS), 32, 1);
}

static bool rewrite_project(const PrefillRouter *router, KernelLaunch *l)
{
    uint32_t rows = arg(l, 5), tokens = arg(l, 6), blocks = arg(l, 7);
    if (!tokens || !multiple_of(rows, PROJECT_TILE) || !multiple_of(blocks, SHORT_STAGE_BLOCKS) ||
        !aligned(l->args[1], 8))
        return false;
    enum PrefillFast kind = blocks % STAGE_BLOCKS ? PF_FAST_PROJECT_SHORT : PF_FAST_PROJECT;
    return use(router, l, kind, rows / PROJECT_TILE, ceil_div(tokens, PROJECT_TILE), 32, 4);
}

static bool rewrite_experts(const PrefillRouter *router, KernelLaunch *l, enum PrefillFast kind, int shape,
                            uint32_t tile)
{
    uint32_t rows = arg(l, shape);
    if (!multiple_of(rows, tile) || !multiple_of(arg(l, shape + 1), STAGE_BLOCKS) || !aligned(l->args[1], 8))
        return false;
    return use(router, l, kind, rows / tile, l->grid[1], 32, 4);
}

static bool rewrite_gate_up(const PrefillRouter *router, KernelLaunch *l)
{
    return rewrite_experts(router, l, PF_FAST_GATE_UP, 7, GATE_UP_ROWS);
}

static bool rewrite_down(const PrefillRouter *router, KernelLaunch *l)
{
    return rewrite_experts(router, l, PF_FAST_DOWN, 8, DOWN_ROWS);
}

static bool rewrite_conv(const PrefillRouter *router, KernelLaunch *l)
{
    uint32_t tokens = arg(l, 4), channels = arg(l, 5), dilation = arg(l, 7);
    if (arg(l, 6) != 4 || (dilation != 1 && dilation != 3) || tokens < 3 * dilation ||
        !multiple_of(channels, CONV_THREADS) || l->args[0] == l->args[3] || !aligned(l->args[2], 16))
        return false;
    return use(router, l, dilation == 1 ? PF_FAST_CONV : PF_FAST_CONV_DILATED, channels / CONV_THREADS,
               ceil_div(tokens, CONV_SPAN), CONV_THREADS, 1);
}

static bool has_index_shape(const KernelLaunch *l, int shape)
{
    return arg(l, shape + 1) && arg(l, shape + 2) == INDEX_HEADS && arg(l, shape + 3) == INDEX_DIM;
}

static bool rewrite_qsa_keys(const PrefillRouter *router, KernelLaunch *l)
{
    if (!has_index_shape(l, 4) || arg(l, 8) != ROPE_DIM)
        return false;
    return use(router, l, PF_FAST_QSA_KEYS, ceil_div(arg(l, 4) % 4 + arg(l, 5), 4), 1, INDEX_DIM, 1);
}

static bool rewrite_qsa_score(const PrefillRouter *router, KernelLaunch *l)
{
    if (!has_index_shape(l, 3))
        return false;
    return use(router, l, PF_FAST_QSA_SCORE, l->grid[0], ceil_div(ceil_div(arg(l, 4), 16), SELECT_BLOCKS), 32,
               SELECT_WARPS);
}

static bool rewrite_flash(const PrefillRouter *router, KernelLaunch *l)
{
    if (!arg(l, 9) || arg(l, 10) != HEADS || arg(l, 11) != KV_HEADS || arg(l, 12) != HEAD_DIM)
        return false;
    uint32_t tiles = ceil_div(arg(l, 9), 16);
    if (!router->remote_cache)
        return use(router, l, PF_FAST_FLASH, HEADS / 4, tiles, 32, 4);
    /* The shared form parks queries in its output until the end. */
    if (l->args[7] == l->args[0] || l->args[7] == l->args[1])
        return false;
    return use(router, l, PF_FAST_FLASH_SHARED, KV_HEADS, tiles, 32, HEADS / KV_HEADS);
}

static const RewriteRule rules[] = {
    {PF_GEMM_F32, PREFILL_FEATURE_SCORES, rewrite_scores},
    {PF_GEMM, PREFILL_FEATURE_PROJECT, rewrite_project},
    {PF_GATE_UP, PREFILL_FEATURE_EXPERTS, rewrite_gate_up},
    {PF_DOWN, PREFILL_FEATURE_EXPERTS, rewrite_down},
    {PF_CONV, PREFILL_FEATURE_CONV, rewrite_conv},
    {PF_QSA_KEY, PREFILL_FEATURE_SELECT, rewrite_qsa_keys},
    {PF_QSA_SCORE, PREFILL_FEATURE_SELECT, rewrite_qsa_score},
    {PF_FLASH, PREFILL_FEATURE_ATTENTION, rewrite_flash},
};

enum PrefillReference prefill_router_classify(const char *name)
{
    for (int i = 0; i < PF_COUNT; i++)
        if (strcmp(reference_names[i], name) == 0)
            return (enum PrefillReference)i;
    return PF_OTHER;
}

const char *prefill_router_reference_name(enum PrefillReference kind) { return reference_names[kind]; }
const char *prefill_router_fast_name(enum PrefillFast kind) { return fast_names[kind]; }
uint32_t prefill_router_arg_count(enum PrefillReference kind)
{
    return kind < PF_COUNT ? reference_args[kind] : 0;
}

void prefill_router_init(PrefillRouter *router, uint32_t features, void *const *fast, LaunchSink sink,
                         void *context)
{
    memset(router, 0, sizeof *router);
    router->features = features;
    for (int i = 0; i < PF_FAST_COUNT; i++)
        router->fast[i] = fast[i];
    router->sink = sink;
    router->context = context;
}

bool prefill_router_submit(const PrefillRouter *router, enum PrefillReference kind,
                           const KernelLaunch *launch)
{
    for (const RewriteRule *rule = rules; rule < rules + sizeof rules / sizeof rules[0]; rule++) {
        if (rule->kind != kind || !(router->features & rule->feature))
            continue;
        KernelLaunch rewritten = *launch;
        if (rule->rewrite(router, &rewritten)) {
            router->sink(router->context, &rewritten);
            return true;
        }
    }
    router->sink(router->context, launch);
    return false;
}
