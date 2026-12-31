#include "prefill_math.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_math_driver.h"
#include "gpu_math_settings.h"
#include "kernel_profile.h"
#include "prefill_router.h"

enum { CARDS = 2, PEER = 1, MAX_KERNELS = 128, DEFAULT_FEATURES = PREFILL_ALL_FEATURES };

typedef struct KnownKernel {
    void *function;
    const char *name;
    enum PrefillReference kind;
} KnownKernel;

typedef struct Card {
    KnownKernel known[MAX_KERNELS];
    uint32_t known_count;
    void *fast[PF_FAST_COUNT + 1];
    PrefillRouter router;
    void *stream;
    uint32_t index;
    enum PrefillReference kind;
} Card;

static struct {
    Card cards[CARDS];
    bool profiling;
} math;

/* Nonzero while prefill launches go through prefill_math_launch. */
uint8_t prefill_math_active;

static int create_event(void **event) { return cuEventCreate(event, 0); }
static const KernelProfileEvents cuda_events = {create_event, cuEventRecord, cuEventElapsedTime};

void prefill_math_register(unsigned card, const char *name, void *function)
{
    Card *c = &math.cards[card];
    if (c->known_count == MAX_KERNELS) {
        fprintf(stderr, "prefill math: too many kernels\n");
        abort();
    }
    c->known[c->known_count++] = (KnownKernel){function, name, prefill_router_classify(name)};
}

void prefill_math_load_card(unsigned card, const char *ptx)
{
    void *module = cuda_load_ptx_mod_raw(ptx);
    for (int i = 0; i < PF_FAST_COUNT; i++)
        math.cards[card].fast[i] = cuda_get_fn_raw(module, prefill_router_fast_name(i));
}

static const KnownKernel *find_kernel(const Card *card, void *function)
{
    for (uint32_t i = 0; i < card->known_count; i++)
        if (card->known[i].function == function)
            return &card->known[i];
    return NULL;
}

/* Expert waves vary in height, so they share one profile row. */
static uint32_t profile_height(enum PrefillReference kind, uint32_t height)
{
    return kind == PF_GATE_UP || kind == PF_DOWN || kind == PF_QUANT_WAVE ? 0 : height;
}

static void launch_timed(const Card *card, const char *name, enum PrefillReference kind, void *function,
                         const LaunchConfig *config)
{
    if (math.profiling)
        kernel_profile_begin_launch(card->index, name, config->grid[0], profile_height(kind, config->grid[1]),
                                    config->stream);
    cuda_launch(function, config);
    if (math.profiling)
        kernel_profile_end_launch();
}

static void issue(void *context, const KernelLaunch *launch)
{
    const Card *card = context;
    void *params[ROUTER_MAX_ARGS];
    for (uint32_t i = 0; i < launch->arg_count; i++)
        params[i] = (void *)&launch->args[i];
    LaunchConfig config = {.params = params, .stream = card->stream};
    memcpy(config.grid, launch->grid, sizeof config.grid);
    memcpy(config.block, launch->block, sizeof config.block);
    launch_timed(card, launch->name, card->kind, launch->function, &config);
}

void prefill_math_launch(void *function, const LaunchConfig *config)
{
    Card *card = &math.cards[pf_installed];
    const KnownKernel *known = find_kernel(card, function);
    if (!known) {
        cuda_launch(function, config);
        return;
    }
    if (known->kind == PF_OTHER || !card->router.features) {
        launch_timed(card, known->name, known->kind, function, config);
        return;
    }
    KernelLaunch launch = {.function = function, .name = known->name,
                           .kind = REF_OTHER,
                           .arg_count = prefill_router_arg_count(known->kind)};
    memcpy(launch.grid, config->grid, sizeof launch.grid);
    memcpy(launch.block, config->block, sizeof launch.block);
    for (uint32_t i = 0; i < launch.arg_count; i++)
        launch.args[i] = *(const uint64_t *)config->params[i];
    card->stream = config->stream;
    card->kind = known->kind;
    prefill_router_submit(&card->router, known->kind, &launch);
}

void prefill_math_begin(bool supported, bool may_profile)
{
    if (!supported)
        return;
    GpuMathSettings settings = {.features = DEFAULT_FEATURES};
    if (!prefill_math_load(getenv("ASM_PREFILL_MATH"), getenv("ASM_PREFILL_MATH_FILE"), PREFILL_ALL_FEATURES,
                           &settings)) {
        fprintf(stderr, "prefill math: invalid ASM_PREFILL_MATH setting\n");
        exit(1);
    }
    for (uint32_t i = 0; i < CARDS; i++) {
        Card *card = &math.cards[i];
        card->index = i;
        prefill_router_init(&card->router, settings.features, card->fast, issue, card);
        card->router.remote_cache = i == PEER;
    }
    math.profiling = false;
    if (settings.profile_every && may_profile) {
        kernel_profile_reset(&cuda_events, 1);
        math.profiling = kernel_profile_begin_token();
    }
    prefill_math_active = math.profiling || settings.features != 0;
}

void prefill_math_drained(unsigned device)
{
    if (math.profiling)
        kernel_profile_collect(device);
}

void prefill_math_end(unsigned tokens)
{
    prefill_math_active = 0;
    if (!math.profiling)
        return;
    for (uint32_t i = 0; i < CARDS; i++)
        kernel_profile_collect(i);
    math.profiling = false;
    const char *path = getenv("ASM_PREFILL_PROFILE");
    FILE *out = path ? fopen(path, "a") : stderr;
    if (!out) {
        fprintf(stderr, "prefill math: cannot open %s\n", path);
        return;
    }
    kernel_profile_write_totals(out, tokens);
    if (out != stderr)
        fclose(out);
}
