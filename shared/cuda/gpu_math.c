/* Connects the decode speedups and the kernel profiler to the engine.
 * Entry points are called through gpu_math.inc. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_math_driver.h"
#include "gpu_math_settings.h"
#include "prefill_math.h"
#include "kernel_profile.h"
#include "launch_router.h"
#include "recurrent_mirror.h"

enum { CARDS = 2, PEER = 1, MAX_KERNELS = 128, HOST_CACHED = 1, RESIDUAL_RESERVE = 1 << 16 };
enum { ALL_FEATURES = (1 << FEATURE_COUNT) - 1, DEFAULT_FEATURES = ALL_FEATURES };

typedef struct Runtime {
    uint64_t device;
    void *context;
} Runtime;

void cuda_check_or_die(int status, const char *what);
void cuda_stream_sync(void *stream);
int cuMemcpyDtoDAsync_v2(uint64_t target, uint64_t source, size_t bytes, void *stream);
int cuMemsetD8Async(uint64_t target, unsigned char value, size_t bytes, void *stream);
int cuCtxGetCurrent(void **context);
int cuCtxSetCurrent(void *context);

extern uint32_t g_expert_cache_mode, g_cfg_hc_d, g_cfg_n_lin_layers;
extern uint64_t g_dual_gpu, g_q2_path, peer_bytes, g_d_h, g_d_hnorm, g_d_hc_inj, g_d_slab;
extern uint64_t g_d_lin_ssm, g_lin_ssm_stride, g_d_lin_cstates, g_lin_cstate_stride;
extern uint64_t peer_pf_base, pf_alloc_bytes;
extern void *g_stream;
extern void (*moe_fence_listeners[2])(uint32_t device);
extern Runtime peer_rt;

typedef struct KnownKernel {
    void *function;
    const char *name;
    enum ReferenceKernel kind;
} KnownKernel;

typedef struct Card {
    KnownKernel known[MAX_KERNELS];
    uint32_t known_count;
    void *fast[FAST_COUNT];
    LaunchRouter router;
} Card;

typedef struct GpuMath {
    Card cards[CARDS];
    uint32_t loaded;
    GpuMathSettings settings;
    RecurrentMirror mirror;
    void *peer_stream;
    void *stream;
    uint64_t home_residual;
    uint64_t local_residual;
    bool in_reply;
    bool profiling;
} GpuMath;

/* Nonzero while launches of the current pass go through gpu_math_launch. */
uint8_t gpu_math_active;
/* Nonzero while the shared expert gate should be projected beside the router. */
uint8_t gpu_math_early_gate;
static GpuMath math;

static int create_event(void **event) { return cuEventCreate(event, 0); }
static const KernelProfileEvents cuda_events = {create_event, cuEventRecord, cuEventElapsedTime};

static void copy_on_peer(uint64_t target, uint64_t source, uint64_t bytes)
{
    cuda_check_or_die(cuMemcpyDtoDAsync_v2(target, source, bytes, math.peer_stream), "gpu math peer copy");
}

static void clear_on_peer(uint64_t target, uint64_t bytes)
{
    cuda_check_or_die(cuMemsetD8Async(target, 0, bytes, math.peer_stream), "gpu math clear");
}

static const MirrorCopies peer_copies = {copy_on_peer, clear_on_peer};

void gpu_math_register(const char *name, void *function)
{
    Card *card = &math.cards[math.loaded % CARDS];
    if (card->known_count == MAX_KERNELS) {
        fprintf(stderr, "gpu math: too many kernels\n");
        abort();
    }
    card->known[card->known_count++] = (KnownKernel){function, name, launch_router_classify(name)};
    prefill_math_register(math.loaded % CARDS, name, function);
}

static void issue(void *context, const KernelLaunch *launch)
{
    (void)context;
    void *params[ROUTER_MAX_ARGS];
    for (uint32_t i = 0; i < launch->arg_count; i++)
        params[i] = (void *)&launch->args[i];
    LaunchConfig config = {.params = params, .stream = math.stream};
    memcpy(config.grid, launch->grid, sizeof config.grid);
    memcpy(config.block, launch->block, sizeof config.block);
    if (math.profiling)
        kernel_profile_begin_launch(pf_installed, launch->name, launch->grid[0], launch->grid[1], math.stream);
    cuda_launch(launch->function, &config);
    if (math.profiling)
        kernel_profile_end_launch();
}

static bool is_supported(void)
{
    return g_dual_gpu && !g_q2_path && peer_bytes && g_expert_cache_mode == HOST_CACHED;
}

static void apply_settings(void)
{
    GpuMathSettings settings = {.features = DEFAULT_FEATURES};
    if (!gpu_math_load(getenv("ASM_GPU_MATH"), getenv("ASM_GPU_MATH_FILE"), ALL_FEATURES, &settings)) {
        fprintf(stderr, "gpu math: invalid ASM_GPU_MATH setting\n");
        exit(1);
    }
    math.settings = settings;
    for (int i = 0; i < CARDS; i++) {
        launch_router_init(&math.cards[i].router, settings.features, math.cards[i].fast, issue, NULL);
        math.cards[i].router.remote_cache = i == PEER;
    }
    kernel_profile_reset(&cuda_events, settings.profile_every);
    MirrorLayout layout = {{{g_d_lin_ssm, g_lin_ssm_stride}, {g_d_lin_cstates, g_lin_cstate_stride}},
                           g_cfg_n_lin_layers, peer_pf_base + RESIDUAL_RESERVE,
                           pf_alloc_bytes > RESIDUAL_RESERVE ? pf_alloc_bytes - RESIDUAL_RESERVE : 0};
    if (!peer_pf_base)
        layout.scratch = 0;
    recurrent_mirror_init(&math.mirror, &layout, &peer_copies);
}

void gpu_math_load_card(const char *ptx, const char *prefill_ptx)
{
    Card *card = &math.cards[math.loaded % CARDS];
    prefill_math_load_card(math.loaded % CARDS, prefill_ptx);
    void *module = cuda_load_ptx_mod_raw(ptx);
    for (int i = 0; i < FAST_COUNT; i++)
        card->fast[i] = cuda_get_fn_raw(module, launch_router_fast_name(i));
    math.loaded++;
}

static const KnownKernel *find_kernel(const Card *card, void *function)
{
    for (uint32_t i = 0; i < card->known_count; i++)
        if (card->known[i].function == function)
            return &card->known[i];
    return NULL;
}

static void redirect_state(KernelLaunch *launch)
{
    int slot, region;
    if (pf_installed != PEER || !(math.settings.features & FEATURE_LOCAL_STATE))
        return;
    if (launch->kind == REF_DELTANET) {
        slot = 5, region = 0;
    } else if (launch->kind == REF_CONV) {
        slot = 1, region = 1;
    } else {
        return;
    }
    if (!math.mirror.held) {
        uint64_t address = launch->args[slot];
        const MirrorRegion *r = &math.mirror.layout.regions[region];
        if (address < r->home || address >= r->home + r->stride * math.mirror.layout.layers)
            return;
        if (!recurrent_mirror_acquire(&math.mirror, (uint32_t)((address - r->home) / r->stride))) {
            math.settings.features &= ~(uint32_t)FEATURE_LOCAL_STATE;
            return;
        }
    }
    launch->args[slot] = recurrent_mirror_resolve(&math.mirror, region, launch->args[slot]);
}

void gpu_math_launch(void *function, const LaunchConfig *config)
{
    Card *card = &math.cards[pf_installed];
    const KnownKernel *known = find_kernel(card, function);
    math.stream = config->stream;
    if (!known) {
        launch_router_flush(&card->router);
        cuda_launch(function, config);
        return;
    }
    KernelLaunch launch = {.function = function, .name = known->name, .kind = known->kind};
    memcpy(launch.grid, config->grid, sizeof launch.grid);
    memcpy(launch.block, config->block, sizeof launch.block);
    launch.arg_count = launch_router_arg_count(known->kind);
    if (!launch.arg_count) {
        launch_router_flush(&card->router);
        if (math.profiling)
            kernel_profile_begin_launch(pf_installed, known->name, config->grid[0], config->grid[1],
                                        config->stream);
        cuda_launch(function, config);
        if (math.profiling)
            kernel_profile_end_launch();
        return;
    }
    for (uint32_t i = 0; i < launch.arg_count; i++)
        launch.args[i] = *(const uint64_t *)config->params[i];
    redirect_state(&launch);
    launch_router_submit(&card->router, &launch);
}

void gpu_math_expect_inject(uint64_t offset, uint64_t shape)
{
    launch_router_expect_inject(&math.cards[pf_installed].router, offset ? g_d_slab + offset : 0, g_d_hnorm,
                                g_d_hc_inj, (uint32_t)shape, (uint32_t)(shape >> 32));
}

void gpu_math_flush(void)
{
    launch_router_flush(&math.cards[pf_installed].router);
}

static void release_mirror(void)
{
    if (!math.mirror.held)
        return;
    void *previous;
    cuda_check_or_die(cuCtxGetCurrent(&previous), "cuCtxGetCurrent");
    cuda_check_or_die(cuCtxSetCurrent(peer_rt.context), "cuCtxSetCurrent");
    recurrent_mirror_release(&math.mirror);
    cuda_stream_sync(math.peer_stream);
    cuda_check_or_die(cuCtxSetCurrent(previous), "cuCtxSetCurrent");
}

void gpu_math_begin_prefill(void)
{
    /* A reply's profile shares the recorder, so it keeps ownership. */
    prefill_math_begin(is_supported(), !math.in_reply);
    moe_fence_listeners[1] = prefill_math_drained;
}

void gpu_math_end_prefill(uint32_t tokens)
{
    moe_fence_listeners[1] = NULL;
    prefill_math_end(tokens);
}

void gpu_math_begin_reply(void)
{
    if (math.in_reply || !is_supported())
        return;
    apply_settings();
    math.in_reply = true;
}

static void write_profile(void)
{
    const char *path = getenv("ASM_KERNEL_PROFILE");
    if (!math.settings.profile_every)
        return;
    FILE *out = path ? fopen(path, "a") : stderr;
    if (!out) {
        fprintf(stderr, "gpu math: cannot open %s\n", path);
        return;
    }
    kernel_profile_write(out);
    if (out != stderr)
        fclose(out);
}

void gpu_math_end_reply(void)
{
    if (!math.in_reply)
        return;
    release_mirror();
    write_profile();
    math.in_reply = false;
}

void gpu_math_begin_pass(void)
{
    if (!is_supported())
        return;
    if (!math.in_reply) {
        apply_settings();
        /* Copying state for a single token costs more than it saves. */
        math.settings.features &= ~(uint32_t)FEATURE_LOCAL_STATE;
    }
    math.profiling = kernel_profile_begin_token();
    gpu_math_active = math.profiling || math.settings.features != 0;
    gpu_math_early_gate = (math.settings.features & FEATURE_PROJECT) != 0;
}

void gpu_math_end_pass(void)
{
    gpu_math_flush();
    if (math.profiling)
        kernel_profile_collect(pf_installed);
    gpu_math_active = gpu_math_early_gate = 0;
}

/* Called after the arriving card is installed. */
void gpu_math_arrive(void)
{
    if (pf_installed != PEER)
        return;
    math.peer_stream = math.stream = g_stream;
    uint64_t bytes = (uint64_t)g_cfg_hc_d * 4;
    if ((math.settings.features & FEATURE_LOCAL_RESIDUAL) && peer_pf_base && bytes <= RESIDUAL_RESERVE) {
        math.home_residual = g_d_h;
        math.local_residual = g_d_h = peer_pf_base;
        copy_on_peer(math.local_residual, math.home_residual, bytes);
    }
}

/* Called before the current card drains. */
void gpu_math_leave(void)
{
    math.stream = g_stream;
    gpu_math_flush();
    if (math.local_residual) {
        copy_on_peer(math.home_residual, math.local_residual, (uint64_t)g_cfg_hc_d * 4);
        g_d_h = math.home_residual;
        math.local_residual = 0;
    }
}

/* Called after the current card drained. */
void gpu_math_drained(void)
{
    if (math.profiling)
        kernel_profile_collect(pf_installed);
}
