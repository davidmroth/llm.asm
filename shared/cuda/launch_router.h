#ifndef LAUNCH_ROUTER_H
#define LAUNCH_ROUTER_H

#include <stdbool.h>
#include <stdint.h>

/* Independently switchable speedups. */
enum GpuMathFeature {
    FEATURE_LOCAL_STATE = 1 << 0,
    FEATURE_LOCAL_RESIDUAL = 1 << 1,
    FEATURE_PROJECT = 1 << 2,
    FEATURE_MIXER = 1 << 3,
    FEATURE_LINEAR = 1 << 4,
    FEATURE_ROUTER = 1 << 5,
    FEATURE_SHARED = 1 << 6,
    FEATURE_ATTENTION = 1 << 7,
    FEATURE_ARGMAX = 1 << 8,
    FEATURE_COUNT = 9
};

/* Reference kernels the router recognizes. */
#define ROUTER_REFERENCE_KERNELS(X)                                                                    \
    X(REF_QUANT, "quantize_q8_0", 3) X(REF_GEMV_Q4, "gemv_q4_0_dp4a", 7) X(REF_GEMV_F32, "gemv_f32", 5) \
    X(REF_NORM, "rmsnorm_zero_centered", 6) X(REF_DOWN, "hc_down_silu_dp4a", 8)                        \
    X(REF_UP, "hc_up_mix_dp4a", 9) X(REF_INJECT, "hc_inject_streams", 5)                               \
    X(REF_CONV, "conv1d_silu_step", 7) X(REF_DELTANET, "deltanet_step", 10)                            \
    X(REF_GATED_NORM, "rmsnorm_gated_sigmoid", 6) X(REF_ROUTER, "moe_router_topk", 5)                  \
    X(REF_SWIGLU, "swiglu_vec", 3) X(REF_ADD_GATED, "add_gated_vec", 4)                                \
    X(REF_QSA_PREP, "qsa_indexer_prep", 13) X(REF_QSA_SCORE, "qsa_score_groups", 7)                    \
    X(REF_SPLITK, "gqa_q4_sparse_splitk", 14) X(REF_REDUCE, "gqa_q4_splitk_reduce", 7)                 \
    X(REF_ARGMAX, "argmax_f32", 3)

#define ROUTER_FAST_KERNELS(X)                                                                         \
    X(FAST_PROJECT_2560, "fast_project_2560") X(FAST_PROJECT_6144, "fast_project_6144")                \
    X(FAST_PROJECT_640, "fast_project_640") X(FAST_DOWN, "fast_down_10240")                            \
    X(FAST_NORM_QUANT, "fast_norm_quant") X(FAST_UP_MIX, "fast_up_mix")                                \
    X(FAST_SWIGLU_QUANT, "fast_swiglu_quant") X(FAST_DELTANET, "fast_deltanet")                        \
    X(FAST_CONV, "fast_conv") X(FAST_GATED_NORM_QUANT, "fast_gated_norm_quant")                        \
    X(FAST_ROUTER, "fast_router") X(FAST_QSA_PREP, "fast_qsa_prep")                                    \
    X(FAST_QSA_SCORE, "fast_qsa_score") X(FAST_SPLITK, "fast_splitk") X(FAST_SPLITK_SHARED, "fast_splitk_shared") X(FAST_REDUCE, "fast_reduce")    \
    X(FAST_ARGMAX, "fast_argmax")

#define ROUTER_ENUM_REF(id, name, count) id,
#define ROUTER_ENUM_FAST(id, name) id,
enum ReferenceKernel { ROUTER_REFERENCE_KERNELS(ROUTER_ENUM_REF) REF_COUNT, REF_OTHER = REF_COUNT };
enum FastKernel { ROUTER_FAST_KERNELS(ROUTER_ENUM_FAST) FAST_COUNT };

enum { ROUTER_MAX_ARGS = 32, ROUTER_MAX_PENDING = 8 };

typedef struct KernelLaunch {
    void *function;
    const char *name;
    enum ReferenceKernel kind;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t arg_count;
    uint64_t args[ROUTER_MAX_ARGS];
} KernelLaunch;

typedef void (*LaunchSink)(void *context, const KernelLaunch *launch);

/* Rewrites a stream of reference launches into fewer, equivalent ones.
 * Launches may be held back, so call launch_router_flush before any other
 * work reads or writes their buffers. */
typedef struct LaunchRouter {
    uint32_t features;
    void *fast[FAST_COUNT];
    LaunchSink sink;
    void *context;
    KernelLaunch pending[ROUTER_MAX_PENDING];
    uint32_t pending_count;
    /* Holds the injection projection of the mixer in flight. */
    uint64_t mixer_inject[5];
    bool has_mixer_inject;
    bool injected_ahead;
    /* The attention cache lives on another card, so reads should be shared. */
    bool remote_cache;
    /* Quantization the last fused launch already produced. */
    uint64_t quantized[3];
} LaunchRouter;

const char *launch_router_reference_name(enum ReferenceKernel kind);
const char *launch_router_fast_name(enum FastKernel kind);
enum ReferenceKernel launch_router_classify(const char *name);
/* Argument count of a reference kernel, or 0 when unknown. */
uint32_t launch_router_arg_count(enum ReferenceKernel kind);

void launch_router_init(LaunchRouter *router, uint32_t features, void *const fast[FAST_COUNT],
                        LaunchSink sink, void *context);
void launch_router_submit(LaunchRouter *router, const KernelLaunch *launch);
void launch_router_flush(LaunchRouter *router);
/* Announces the gemv_f32 that will close the mixer about to start. */
void launch_router_expect_inject(LaunchRouter *router, uint64_t w, uint64_t x, uint64_t y,
                                 uint32_t rows, uint32_t columns);

#endif
