/* Flat interface that lets kernels/router_probe.py drive the launch router. */
#include <stdint.h>
#include <string.h>

#include "launch_router.h"
#include "prefill_router.h"

typedef void (*ProbeSink)(const char *name, const uint32_t *grid, const uint32_t *block, uint32_t count,
                          const uint64_t *args);

static LaunchRouter router;
static ProbeSink probe_sink;

static void forward(void *context, const KernelLaunch *launch)
{
    (void)context;
    probe_sink(launch->name, launch->grid, launch->block, launch->arg_count, launch->args);
}

void probe_init(uint32_t features, ProbeSink sink)
{
    void *fast[FAST_COUNT] = {0};
    probe_sink = sink;
    launch_router_init(&router, features, fast, forward, NULL);
}

void probe_submit(const char *name, const uint32_t *grid, const uint32_t *block, uint32_t count,
                  const uint64_t *args)
{
    KernelLaunch launch = {.kind = launch_router_classify(name), .arg_count = count};
    launch.name = name;
    if (launch.kind < REF_COUNT)
        launch.name = launch_router_reference_name(launch.kind);
    memcpy(launch.grid, grid, sizeof launch.grid);
    memcpy(launch.block, block, sizeof launch.block);
    memcpy(launch.args, args, count * sizeof args[0]);
    launch_router_submit(&router, &launch);
}

void probe_expect_inject(uint64_t w, uint64_t x, uint64_t y, uint32_t rows, uint32_t columns)
{
    launch_router_expect_inject(&router, w, x, y, rows, columns);
}

void probe_flush(void) { launch_router_flush(&router); }

void probe_set_remote(void) { router.remote_cache = true; }

static PrefillRouter prefill_router;

void probe_prefill_init(uint32_t features, ProbeSink sink)
{
    void *fast[PF_FAST_COUNT + 1] = {0};
    probe_sink = sink;
    prefill_router_init(&prefill_router, features, fast, forward, NULL);
}

void probe_prefill_set_remote(void) { prefill_router.remote_cache = true; }

uint32_t probe_prefill_arg_count(const char *name)
{
    return prefill_router_arg_count(prefill_router_classify(name));
}

void probe_prefill_submit(const char *name, const uint32_t *grid, const uint32_t *block, uint32_t count,
                          const uint64_t *args)
{
    KernelLaunch launch = {.name = name, .kind = REF_OTHER, .arg_count = count};
    memcpy(launch.grid, grid, sizeof launch.grid);
    memcpy(launch.block, block, sizeof launch.block);
    memcpy(launch.args, args, count * sizeof args[0]);
    prefill_router_submit(&prefill_router, prefill_router_classify(name), &launch);
}
