#include "launch_router.h"

#include <string.h>

enum {
    HIDDEN = 2560, STREAMS = 4, LOWRANK = 320, SHARED = 640, V_HEADS = 48, K_HEADS = 16, LIN_DIM = 128,
    EXPERTS = 512, TOPK = 10, HEADS = 24, KV_HEADS = 2, HEAD_DIM = 256, SPLITS = 32,
    SEGMENTS = 6, ROWS_PER_CTA = 4, UP_CTAS = 80, SCORE_CTAS = 256
};

#define REF_NAME(id, name, count) name,
#define REF_ARGS(id, name, count) count,
#define FAST_NAME(id, name) name,
static const char *const reference_names[REF_COUNT] = {ROUTER_REFERENCE_KERNELS(REF_NAME)};
static const uint8_t reference_args[REF_COUNT] = {ROUTER_REFERENCE_KERNELS(REF_ARGS)};
static const char *const fast_names[FAST_COUNT] = {ROUTER_FAST_KERNELS(FAST_NAME)};

const char *launch_router_reference_name(enum ReferenceKernel kind) { return reference_names[kind]; }
const char *launch_router_fast_name(enum FastKernel kind) { return fast_names[kind]; }
uint32_t launch_router_arg_count(enum ReferenceKernel kind) { return kind < REF_COUNT ? reference_args[kind] : 0; }

enum ReferenceKernel launch_router_classify(const char *name)
{
    for (int kind = 0; kind < REF_COUNT; kind++)
        if (strcmp(reference_names[kind], name) == 0)
            return kind;
    return REF_OTHER;
}

void launch_router_init(LaunchRouter *router, uint32_t features, void *const fast[FAST_COUNT],
                        LaunchSink sink, void *context)
{
    memset(router, 0, sizeof *router);
    router->features = features;
    memcpy(router->fast, fast, sizeof router->fast);
    router->sink = sink;
    router->context = context;
}

static bool has(const LaunchRouter *router, uint32_t feature) { return (router->features & feature) != 0; }
static uint32_t word(const KernelLaunch *launch, int index) { return (uint32_t)launch->args[index]; }

static KernelLaunch make_launch(const LaunchRouter *router, enum FastKernel kind, uint32_t gx, uint32_t gy,
                                uint32_t bx, uint32_t by)
{
    KernelLaunch launch = {.function = router->fast[kind], .name = fast_names[kind], .kind = REF_OTHER,
                           .grid = {gx, gy, 1}, .block = {bx, by, 1}};
    return launch;
}

static void push(KernelLaunch *launch, uint64_t value) { launch->args[launch->arg_count++] = value; }

static void emit(LaunchRouter *router, const KernelLaunch *launch) { router->sink(router->context, launch); }

static void hold(LaunchRouter *router, const KernelLaunch *launch)
{
    router->pending[router->pending_count++] = *launch;
}

static void emit_pending(LaunchRouter *router)
{
    for (uint32_t i = 0; i < router->pending_count; i++)
        emit(router, &router->pending[i]);
    router->pending_count = 0;
}

/* ---- Grouped projections ---- */

typedef struct Projection {
    uint64_t w, s, y, x;
    uint32_t rows, columns;
} Projection;

static bool is_projection(enum ReferenceKernel kind) { return kind == REF_GEMV_Q4 || kind == REF_GEMV_F32; }

static Projection read_projection(const KernelLaunch *launch)
{
    const uint64_t *a = launch->args;
    if (launch->kind == REF_GEMV_F32)
        return (Projection){a[0], 0, a[2], a[1], word(launch, 3), word(launch, 4)};
    return (Projection){a[0], a[1], a[4], a[2], word(launch, 5), word(launch, 6) * 32};
}

static bool find_project_kernel(uint32_t columns, enum FastKernel *kind)
{
    switch (columns) {
    case 2560: *kind = FAST_PROJECT_2560; return true;
    case 6144: *kind = FAST_PROJECT_6144; return true;
    case 640: *kind = FAST_PROJECT_640; return true;
    default: return false;
    }
}

static bool can_project(const KernelLaunch *launch)
{
    enum FastKernel kind;
    Projection p = read_projection(launch);
    if (!find_project_kernel(p.columns, &kind) || p.rows == 0)
        return false;
    return launch->kind == REF_GEMV_F32 || (p.s != 0 && p.rows % ROWS_PER_CTA == 0);
}

static uint32_t push_segment(KernelLaunch *launch, Projection p, uint32_t ctas)
{
    ctas += p.s ? p.rows / ROWS_PER_CTA : p.rows;
    push(launch, p.w);
    push(launch, p.s);
    push(launch, p.y);
    push(launch, ctas);
    return ctas;
}

static void close_segments(LaunchRouter *router, KernelLaunch *launch, int used, uint32_t ctas)
{
    for (; used < SEGMENTS; used++)
        push_segment(launch, (Projection){0}, ctas);
    launch->grid[0] = ctas;
    emit(router, launch);
}

static void emit_group(LaunchRouter *router)
{
    enum FastKernel kind = FAST_PROJECT_2560;
    find_project_kernel(read_projection(&router->pending[0]).columns, &kind);
    KernelLaunch group = make_launch(router, kind, 0, 1, 32, ROWS_PER_CTA);
    group.arg_count = 3;
    uint32_t ctas = 0;
    for (uint32_t i = 0; i < router->pending_count; i++) {
        const KernelLaunch *member = &router->pending[i];
        if (member->kind == REF_GEMV_Q4) {
            group.args[0] = member->args[2];
            group.args[1] = member->args[3];
        } else {
            group.args[2] = member->args[1];
        }
        ctas = push_segment(&group, read_projection(member), ctas);
    }
    router->pending_count = 0;
    close_segments(router, &group, group.arg_count / 4, ctas);
}

static bool joins_group(const LaunchRouter *router, const KernelLaunch *launch)
{
    if (!is_projection(launch->kind) || !can_project(launch) || router->pending_count == SEGMENTS)
        return false;
    Projection next = read_projection(launch);
    for (uint32_t i = 0; i < router->pending_count; i++) {
        const KernelLaunch *member = &router->pending[i];
        Projection p = read_projection(member);
        if (p.columns != next.columns || p.y == next.y || p.y == next.x || p.x == next.y)
            return false;
        if (member->kind == launch->kind && p.x != next.x)
            return false;
    }
    return true;
}

void launch_router_flush(LaunchRouter *router)
{
    router->quantized[0] = 0;
    if (router->pending_count && is_projection(router->pending[0].kind))
        emit_group(router);
    else
        emit_pending(router);
}

/* ---- Fused sequences ---- */

static bool is_quant_of(const KernelLaunch *launch, uint64_t source, uint32_t count)
{
    return launch->kind == REF_QUANT && launch->args[0] == source && launch->grid[0] == count / 32;
}

static bool is_mixer_norm(const KernelLaunch *launch)
{
    return launch->kind == REF_NORM && launch->grid[0] == STREAMS && word(launch, 3) == HIDDEN &&
           word(launch, 4) == 0 && launch->args[0] != launch->args[2];
}

static bool is_mixer_inject(const KernelLaunch *launch)
{
    return launch->kind == REF_INJECT && word(launch, 3) == STREAMS && word(launch, 4) == HIDDEN;
}

static bool is_mixer_up(const KernelLaunch *launch, const KernelLaunch *quant)
{
    return launch->kind == REF_UP && launch->args[2] == quant->args[1] && launch->args[3] == quant->args[2] &&
           word(launch, 6) == STREAMS && word(launch, 7) == HIDDEN && word(launch, 8) == LOWRANK / 32;
}

static const KernelLaunch *find_pending(const LaunchRouter *router, enum ReferenceKernel kind)
{
    for (uint32_t i = 0; i < router->pending_count; i++)
        if (router->pending[i].kind == kind)
            return &router->pending[i];
    return NULL;
}

static void emit_norm_quant(LaunchRouter *router, const KernelLaunch *norm, const KernelLaunch *quant)
{
    const KernelLaunch *inject = find_pending(router, REF_INJECT);
    const KernelLaunch *gated = find_pending(router, REF_ADD_GATED);
    KernelLaunch fused = make_launch(router, FAST_NORM_QUANT, STREAMS, 1, 256, 1);
    const uint64_t args[] = {norm->args[0], norm->args[1], norm->args[2], quant->args[1], quant->args[2],
                             inject ? inject->args[1] : 0, inject ? inject->args[2] : 0,
                             gated ? gated->args[1] : 0, gated ? gated->args[2] : 0, norm->args[5]};
    memcpy(fused.args, args, sizeof args);
    fused.arg_count = sizeof args / sizeof args[0];
    router->pending_count = 0;
    emit(router, &fused);
}

static void emit_fused(LaunchRouter *router, KernelLaunch *fused, const uint64_t *args, uint32_t count)
{
    memcpy(fused->args, args, count * sizeof args[0]);
    fused->arg_count = count;
    router->pending_count = 0;
    emit(router, fused);
}

/* Extends or completes the held sequence. Returns false when `next` does not fit. */
static bool continue_sequence(LaunchRouter *router, const KernelLaunch *next)
{
    const KernelLaunch *last = &router->pending[router->pending_count - 1];
    const uint64_t *a = last->args, *b = next->args;
    KernelLaunch fused;
    switch (last->kind) {
    case REF_ADD_GATED:
        if (!is_mixer_inject(next) || b[1] != a[0])
            return false;
        hold(router, next);
        return true;
    case REF_INJECT:
        if (!is_mixer_norm(next) || b[0] != a[0])
            return false;
        hold(router, next);
        return true;
    case REF_NORM:
        if (!is_quant_of(next, a[2], HIDDEN * STREAMS))
            return false;
        emit_norm_quant(router, last, next);
        return true;
    case REF_QUANT:
        if (!is_mixer_up(next, last))
            return false;
        fused = make_launch(router, FAST_UP_MIX, UP_CTAS, 1, 256, 1);
        memcpy(router->quantized, (uint64_t[]){b[5], a[1], a[2]}, sizeof router->quantized);
        emit_fused(router, &fused, (uint64_t[]){b[0], b[1], a[0], a[1], a[2], b[4], b[5]}, 7);
        return true;
    case REF_SWIGLU:
        if (!is_quant_of(next, a[1], SHARED))
            return false;
        fused = make_launch(router, FAST_SWIGLU_QUANT, SHARED / 32, 1, 32, 1);
        emit_fused(router, &fused, (uint64_t[]){a[0], a[1], b[1], b[2]}, 4);
        return true;
    case REF_GATED_NORM:
        if (!is_quant_of(next, a[3], V_HEADS * LIN_DIM))
            return false;
        fused = make_launch(router, FAST_GATED_NORM_QUANT, V_HEADS, 1, LIN_DIM, 1);
        emit_fused(router, &fused, (uint64_t[]){a[0], a[1], a[2], a[3], b[1], b[2], a[5]}, 7);
        return true;
    default:
        return false;
    }
}

static bool starts_sequence(const LaunchRouter *router, const KernelLaunch *launch)
{
    switch (launch->kind) {
    case REF_ADD_GATED:
        return has(router, FEATURE_SHARED) && has(router, FEATURE_MIXER) && word(launch, 3) == HIDDEN;
    case REF_INJECT: return has(router, FEATURE_MIXER) && is_mixer_inject(launch);
    case REF_NORM: return has(router, FEATURE_MIXER) && is_mixer_norm(launch);
    case REF_QUANT: return has(router, FEATURE_MIXER) && launch->grid[0] == LOWRANK / 32;
    case REF_SWIGLU: return has(router, FEATURE_SHARED) && word(launch, 2) == SHARED;
    case REF_GATED_NORM:
        return has(router, FEATURE_LINEAR) && launch->grid[0] == V_HEADS && word(launch, 4) == LIN_DIM;
    default: return false;
    }
}

/* ---- Mixer down projection ---- */

void launch_router_expect_inject(LaunchRouter *router, uint64_t w, uint64_t x, uint64_t y, uint32_t rows,
                                 uint32_t columns)
{
    const uint64_t args[5] = {w, x, y, rows, columns};
    memcpy(router->mixer_inject, args, sizeof args);
    router->has_mixer_inject = w != 0 && rows == STREAMS && columns == HIDDEN * STREAMS;
    router->injected_ahead = false;
}

static bool is_announced_inject(const LaunchRouter *router, const KernelLaunch *launch)
{
    const uint64_t *a = router->mixer_inject;
    return router->injected_ahead && launch->kind == REF_GEMV_F32 && launch->args[0] == a[0] &&
           launch->args[1] == a[1] && launch->args[2] == a[2] && word(launch, 3) == a[3] &&
           word(launch, 4) == a[4];
}

static bool route_down(LaunchRouter *router, const KernelLaunch *launch)
{
    if (!has(router, FEATURE_MIXER) || word(launch, 5) != LOWRANK || word(launch, 6) != HIDDEN * STREAMS / 32)
        return false;
    KernelLaunch down = make_launch(router, FAST_DOWN, 0, 1, 32, ROWS_PER_CTA);
    const uint64_t *inject = router->mixer_inject;
    push(&down, launch->args[2]);
    push(&down, launch->args[3]);
    push(&down, router->has_mixer_inject ? inject[1] : 0);
    push(&down, launch->args[7]);
    uint32_t ctas = 0;
    if (router->has_mixer_inject)
        ctas = push_segment(&down, (Projection){inject[0], 0, inject[2], inject[1], STREAMS, 0}, ctas);
    ctas = push_segment(&down, read_projection(launch), ctas);
    router->injected_ahead = router->has_mixer_inject;
    close_segments(router, &down, router->has_mixer_inject ? 2 : 1, ctas);
    router->has_mixer_inject = false;
    return true;
}

/* ---- Drop-in replacements ---- */

typedef struct Replacement {
    enum FastKernel kind;
    uint32_t gx, gy, bx, by;
} Replacement;

static bool replace_linear(const KernelLaunch *l, Replacement *r)
{
    if (l->kind == REF_CONV && word(l, 5) == 4 && word(l, 6) == 1 && l->args[2] % 16 == 0)
        *r = (Replacement){FAST_CONV, l->grid[0], 1, 256, 1};
    else if (l->kind == REF_DELTANET && word(l, 7) == K_HEADS && word(l, 8) == V_HEADS && word(l, 9) == LIN_DIM)
        *r = (Replacement){FAST_DELTANET, V_HEADS, LIN_DIM / 32, 32, 1};
    else
        return false;
    return true;
}

static bool replace_attention(const KernelLaunch *l, bool remote, Replacement *r)
{
    if (l->kind == REF_QSA_PREP && word(l, 7) == 4 && word(l, 8) == 128 && word(l, 9) == 64)
        *r = (Replacement){FAST_QSA_PREP, 5, 1, 128, 1};
    else if (l->kind == REF_QSA_SCORE && word(l, 4) == 4 && word(l, 5) == 128)
        *r = (Replacement){FAST_QSA_SCORE, SCORE_CTAS, 1, 256, 1};
    else if (l->kind == REF_SPLITK && word(l, 9) == HEADS && word(l, 10) == KV_HEADS &&
             word(l, 11) == HEAD_DIM && word(l, 13) == SPLITS)
        *r = remote ? (Replacement){FAST_SPLITK_SHARED, KV_HEADS, SPLITS, 32, HEADS / KV_HEADS}
                    : (Replacement){FAST_SPLITK, HEADS, SPLITS, 32, 1};
    else if (l->kind == REF_REDUCE && word(l, 4) == HEADS && word(l, 5) == HEAD_DIM && word(l, 6) == SPLITS)
        *r = (Replacement){FAST_REDUCE, HEADS, 4, 64, 1};
    else
        return false;
    return true;
}

static bool find_replacement(const LaunchRouter *router, const KernelLaunch *l, Replacement *r)
{
    switch (l->kind) {
    case REF_CONV: case REF_DELTANET:
        return has(router, FEATURE_LINEAR) && replace_linear(l, r);
    case REF_QSA_PREP: case REF_QSA_SCORE: case REF_SPLITK: case REF_REDUCE:
        return has(router, FEATURE_ATTENTION) && replace_attention(l, router->remote_cache, r);
    case REF_ROUTER:
        *r = (Replacement){FAST_ROUTER, 1, 1, 32, 1};
        return has(router, FEATURE_ROUTER) && word(l, 3) == EXPERTS && word(l, 4) == TOPK;
    case REF_ARGMAX:
        *r = (Replacement){FAST_ARGMAX, 1, 1, 1024, 1};
        return has(router, FEATURE_ARGMAX) && word(l, 2) < (1u << 24);
    default:
        return false;
    }
}

static void route_single(LaunchRouter *router, const KernelLaunch *launch)
{
    Replacement r;
    if (starts_sequence(router, launch) ||
        (has(router, FEATURE_PROJECT) && is_projection(launch->kind) && can_project(launch))) {
        hold(router, launch);
    } else if (launch->kind == REF_DOWN && route_down(router, launch)) {
        return;
    } else if (find_replacement(router, launch, &r)) {
        KernelLaunch fast = make_launch(router, r.kind, r.gx, r.gy, r.bx, r.by);
        memcpy(fast.args, launch->args, sizeof fast.args);
        fast.arg_count = launch->arg_count;
        emit(router, &fast);
    } else {
        emit(router, launch);
    }
}

/* True when `launch` repeats the quantization already produced. Any other
 * launch that may overwrite those buffers forgets it. */
static bool is_already_quantized(LaunchRouter *router, const KernelLaunch *launch)
{
    const uint64_t *q = router->quantized;
    if (!q[0] || launch->kind == REF_GEMV_F32 || launch->kind == REF_ROUTER)
        return false;
    bool same = is_quant_of(launch, q[0], HIDDEN) && launch->args[1] == q[1] && launch->args[2] == q[2];
    router->quantized[0] = 0;
    return same;
}

void launch_router_submit(LaunchRouter *router, const KernelLaunch *launch)
{
    if (is_already_quantized(router, launch))
        return;
    if (is_announced_inject(router, launch)) {
        router->injected_ahead = false;
        return;
    }
    if (router->pending_count) {
        if (is_projection(router->pending[0].kind)) {
            if (joins_group(router, launch)) {
                hold(router, launch);
                return;
            }
        } else if (continue_sequence(router, launch)) {
            return;
        }
        launch_router_flush(router);
    }
    route_single(router, launch);
}
