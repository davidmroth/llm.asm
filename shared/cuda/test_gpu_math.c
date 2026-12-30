#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_math_settings.h"
#include "kernel_profile.h"
#include "launch_router.h"
#include "recurrent_mirror.h"

#define CHECK(condition)                                                                               \
    do {                                                                                               \
        if (!(condition)) {                                                                            \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);                            \
            exit(1);                                                                                   \
        }                                                                                              \
    } while (0)

enum { ALL = (1 << FEATURE_COUNT) - 1 };

static LaunchRouter router;
static KernelLaunch issued[16];
static int issued_count;

static void record(void *context, const KernelLaunch *launch)
{
    (void)context;
    CHECK(issued_count < 16);
    issued[issued_count++] = *launch;
}

static void start(uint32_t features)
{
    void *fast[FAST_COUNT] = {0};
    launch_router_init(&router, features, fast, record, NULL);
    issued_count = 0;
}

static void submit(enum ReferenceKernel kind, uint32_t grid, const uint64_t *args)
{
    KernelLaunch launch = {.name = launch_router_reference_name(kind), .kind = kind, .grid = {grid, 1, 1},
                           .block = {32, 4, 1}, .arg_count = launch_router_arg_count(kind)};
    memcpy(launch.args, args, launch.arg_count * sizeof args[0]);
    launch_router_submit(&router, &launch);
}

#define SUBMIT(kind, grid, ...) submit(kind, grid, (const uint64_t[]){__VA_ARGS__})
static bool was(int i, const char *name) { return i < issued_count && strcmp(issued[i].name, name) == 0; }

static void test_disabled_router_passes_launches_through(void)
{
    start(0);
    SUBMIT(REF_GEMV_Q4, 2, 100, 200, 300, 400, 500, 8, 80);
    CHECK(issued_count == 1 && was(0, "gemv_q4_0_dp4a"));
}

static void test_projections_share_one_launch(void)
{
    start(FEATURE_PROJECT);
    SUBMIT(REF_GEMV_Q4, 2, 100, 200, 300, 400, 500, 8, 80);
    SUBMIT(REF_GEMV_F32, 1, 600, 700, 800, 3, 2560);
    CHECK(issued_count == 0);
    launch_router_flush(&router);
    CHECK(issued_count == 1 && was(0, "fast_project_2560"));
    CHECK(issued[0].grid[0] == 5 && issued[0].arg_count == 27);
    CHECK(issued[0].args[0] == 300 && issued[0].args[1] == 400 && issued[0].args[2] == 700);
    CHECK(issued[0].args[6] == 2 && issued[0].args[10] == 5 && issued[0].args[26] == 5);
}

static void test_dependent_projections_stay_apart(void)
{
    start(FEATURE_PROJECT);
    SUBMIT(REF_GEMV_F32, 1, 100, 200, 300, 4, 2560);
    SUBMIT(REF_GEMV_F32, 1, 100, 300, 400, 4, 2560);
    launch_router_flush(&router);
    CHECK(issued_count == 2);
}

static void test_unsupported_shape_keeps_reference(void)
{
    start(ALL);
    SUBMIT(REF_GEMV_Q4, 2, 100, 200, 300, 400, 500, 8, 64);
    SUBMIT(REF_ROUTER, 1, 100, 200, 300, 256, 8);
    CHECK(was(0, "gemv_q4_0_dp4a") && was(1, "moe_router_topk"));
}

static void test_injection_norm_and_quant_fuse(void)
{
    start(FEATURE_MIXER | FEATURE_SHARED);
    SUBMIT(REF_ADD_GATED, 10, 20, 30, 40, 2560);
    SUBMIT(REF_INJECT, 10, 10, 20, 50, 4, 2560);
    SUBMIT(REF_NORM, 4, 10, 60, 70, 2560, 0, 99);
    SUBMIT(REF_QUANT, 320, 70, 80, 90);
    CHECK(issued_count == 1 && was(0, "fast_norm_quant"));
    const uint64_t expected[] = {10, 60, 70, 80, 90, 20, 50, 30, 40, 99};
    CHECK(memcmp(issued[0].args, expected, sizeof expected) == 0);
}

static void test_broken_sequence_replays_in_order(void)
{
    start(FEATURE_MIXER);
    SUBMIT(REF_INJECT, 10, 10, 20, 50, 4, 2560);
    SUBMIT(REF_NORM, 4, 10, 60, 70, 2560, 0, 99);
    SUBMIT(REF_ARGMAX, 1, 70, 80, 100);
    CHECK(issued_count == 3 && was(0, "hc_inject_streams") && was(1, "rmsnorm_zero_centered") &&
          was(2, "argmax_f32"));
}

static void test_announced_injection_runs_with_down_projection(void)
{
    start(FEATURE_MIXER);
    launch_router_expect_inject(&router, 900, 70, 950, 4, 10240);
    SUBMIT(REF_DOWN, 80, 100, 200, 300, 400, 500, 320, 320, 7);
    SUBMIT(REF_QUANT, 10, 500, 300, 400);
    SUBMIT(REF_UP, 640, 110, 210, 300, 400, 70, 600, 4, 2560, 10);
    SUBMIT(REF_GEMV_F32, 1, 900, 70, 950, 4, 10240);
    CHECK(issued_count == 2 && was(0, "fast_down_10240") && was(1, "fast_up_mix"));
    CHECK(issued[0].grid[0] == 84 && issued[0].args[2] == 70 && issued[0].args[3] == 7);
    CHECK(issued[1].args[2] == 500 && issued[1].args[6] == 600);
}

static void test_injection_runs_when_down_was_not_routed(void)
{
    start(FEATURE_PROJECT);
    launch_router_expect_inject(&router, 900, 70, 950, 4, 10240);
    SUBMIT(REF_DOWN, 80, 100, 200, 300, 400, 500, 320, 320, 7);
    SUBMIT(REF_GEMV_F32, 1, 900, 70, 950, 4, 10240);
    CHECK(was(1, "gemv_f32"));
}

static void mix_output(void)
{
    SUBMIT(REF_QUANT, 10, 500, 300, 400);
    SUBMIT(REF_UP, 640, 110, 210, 300, 400, 70, 600, 4, 2560, 10);
}

static void test_mixed_output_is_not_quantized_twice(void)
{
    start(FEATURE_MIXER);
    mix_output();
    SUBMIT(REF_GEMV_F32, 1, 900, 600, 950, 512, 2560);
    SUBMIT(REF_QUANT, 80, 600, 300, 400);
    CHECK(issued_count == 2);
    SUBMIT(REF_QUANT, 80, 600, 300, 400);
    CHECK(issued_count == 3 && was(2, "quantize_q8_0"));
}

static void test_flush_forgets_quantized_output(void)
{
    start(FEATURE_MIXER);
    mix_output();
    launch_router_flush(&router);
    SUBMIT(REF_QUANT, 80, 600, 300, 400);
    CHECK(issued_count == 2 && was(1, "quantize_q8_0"));
}

static void test_remote_cache_shares_attention_reads(void)
{
    start(FEATURE_ATTENTION);
    router.remote_cache = true;
    SUBMIT(REF_SPLITK, 4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 24, 2, 256, 512, 32);
    CHECK(was(0, "fast_splitk_shared") && issued[0].grid[0] == 2 && issued[0].block[1] == 12);
}

static void test_settings_parse(void)
{
    GpuMathSettings s = {0};
    CHECK(gpu_math_parse("all,-mixer,profile=8\n", ALL, &s));
    CHECK(s.features == (ALL & ~FEATURE_MIXER) && s.profile_every == 8);
    CHECK(gpu_math_parse("none,router", ALL, &s) && s.features == FEATURE_ROUTER);
}

static void test_settings_reject_unknown_entries(void)
{
    GpuMathSettings s = {FEATURE_LINEAR, 0};
    CHECK(!gpu_math_parse("all,warp", ALL, &s) && s.features == FEATURE_LINEAR);
    CHECK(!gpu_math_parse("profile=-1", ALL, &s));
    CHECK(!gpu_math_load(NULL, "/nonexistent/gpu-math", ALL, &s));
    CHECK(strcmp(gpu_math_feature_name(FEATURE_COUNT - 1), "argmax") == 0);
}

static unsigned char memory[4096];
static void copy_bytes(uint64_t t, uint64_t s, uint64_t n) { memcpy(memory + t, memory + s, n); }
static void clear_bytes(uint64_t t, uint64_t n) { memset(memory + t, 0, n); }

static RecurrentMirror make_mirror(uint64_t scratch_bytes)
{
    RecurrentMirror mirror;
    MirrorLayout layout = {{{256, 128}, {1024, 16}}, 4, 2048, scratch_bytes};
    recurrent_mirror_init(&mirror, &layout, &(MirrorCopies){copy_bytes, clear_bytes});
    memset(memory, 0, sizeof memory);
    memory[512] = 5;
    memory[1056] = 6;
    return mirror;
}

static void test_mirror_round_trips_state(void)
{
    RecurrentMirror mirror = make_mirror(1024);
    CHECK(recurrent_mirror_acquire(&mirror, 2));
    uint64_t local = recurrent_mirror_resolve(&mirror, 0, 512);
    CHECK(local == 2048 && memory[local] == 5);
    CHECK(memory[recurrent_mirror_resolve(&mirror, 1, 1056)] == 6);
    memory[local] = 9;
    recurrent_mirror_release(&mirror);
    CHECK(memory[512] == 9 && memory[2048] == 0);
    CHECK(recurrent_mirror_resolve(&mirror, 0, 512) == 512);
}

static void test_mirror_declines_small_scratch(void)
{
    RecurrentMirror mirror = make_mirror(256);
    CHECK(!recurrent_mirror_acquire(&mirror, 2) && !mirror.held);
}

static int events_made;
static int fake_create(void **e) { *e = (void *)(intptr_t)++events_made; return 0; }
static int fake_record(void *e, void *s) { (void)e; (void)s; return 0; }
static float next_ms;
static int fake_elapsed(float *ms, void *a, void *b) { (void)a; (void)b; *ms = next_ms; return 0; }
static int broken_elapsed(float *ms, void *a, void *b) { (void)ms; (void)a; (void)b; return 1; }

static void time_launch(const char *name, float ms)
{
    next_ms = ms;
    kernel_profile_begin_launch(1, name, 4, 1, NULL);
    kernel_profile_end_launch();
    kernel_profile_collect(1);
}

static void test_profile_ranks_slowest_first(void)
{
    kernel_profile_reset(&(KernelProfileEvents){fake_create, fake_record, fake_elapsed}, 2);
    CHECK(kernel_profile_begin_token());
    time_launch("a", 1);
    time_launch("b", 5);
    time_launch("a", 1);
    CHECK(!kernel_profile_begin_token());
    uint32_t count;
    const KernelProfileRow *rows = kernel_profile_rows(&count);
    CHECK(count == 2 && strcmp(rows[0].name, "b") == 0 && rows[1].launches == 2 && rows[1].card == 1);
    CHECK(kernel_profile_tokens() == 1);
}

static void test_profile_stops_after_event_failure(void)
{
    kernel_profile_reset(&(KernelProfileEvents){fake_create, fake_record, broken_elapsed}, 1);
    CHECK(kernel_profile_begin_token());
    time_launch("a", 1);
    CHECK(!kernel_profile_begin_token());
}

int main(void)
{
    test_disabled_router_passes_launches_through();
    test_projections_share_one_launch();
    test_dependent_projections_stay_apart();
    test_unsupported_shape_keeps_reference();
    test_injection_norm_and_quant_fuse();
    test_broken_sequence_replays_in_order();
    test_announced_injection_runs_with_down_projection();
    test_injection_runs_when_down_was_not_routed();
    test_mixed_output_is_not_quantized_twice();
    test_flush_forgets_quantized_output();
    test_remote_cache_shares_attention_reads();
    test_settings_parse();
    test_settings_reject_unknown_entries();
    test_mirror_round_trips_state();
    test_mirror_declines_small_scratch();
    test_profile_ranks_slowest_first();
    test_profile_stops_after_event_failure();
    puts("gpu math tests passed");
    return 0;
}
