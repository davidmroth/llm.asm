#ifndef PREFILL_ROUTER_H
#define PREFILL_ROUTER_H

#include <stdbool.h>
#include <stdint.h>

#include "launch_router.h"

/* Independently switchable prefill speedups. */
enum PrefillFeature {
    PREFILL_FEATURE_SCORES = 1 << 0,
    PREFILL_FEATURE_PROJECT = 1 << 1,
    PREFILL_FEATURE_EXPERTS = 1 << 2,
    PREFILL_FEATURE_CONV = 1 << 3,
    PREFILL_FEATURE_SELECT = 1 << 4,
    PREFILL_FEATURE_ATTENTION = 1 << 5,
    PREFILL_FEATURE_COUNT = 6,
    PREFILL_ALL_FEATURES = (1 << PREFILL_FEATURE_COUNT) - 1
};

/* Reference prefill kernels the router recognizes, with argument counts. */
#define PREFILL_REFERENCE_KERNELS(X)                                                                   \
    X(PF_QUANT, "quantize_q8_0_blockmajor", 6) X(PF_QUANT_WAVE, "quantize_q8_0_wave", 6)               \
    X(PF_GEMM, "gemm_q4_0_tc", 8) X(PF_BUCKET, "moe_bucket_tokens", 9)                                 \
    X(PF_GATE_UP, "moe_gate_up_grouped_tc", 10) X(PF_DOWN, "moe_down_grouped_tc", 11)                  \
    X(PF_SUM, "sum_experts", 4) X(PF_NORM, "rmsnorm_zero_centered_batched", 10)                        \
    X(PF_GEMM_F32, "gemm_f32_batched", 8) X(PF_MIX, "hc_mix_streams_batched", 6)                       \
    X(PF_INJECT, "hc_inject_streams_batched", 8) X(PF_SWIGLU, "swiglu_vec_batched", 4)                 \
    X(PF_TOPK, "moe_router_topk_batched", 5) X(PF_CONV, "conv1d_silu_batched", 8)                      \
    X(PF_GATED_NORM, "rmsnorm_gated_sigmoid_batched", 10) X(PF_WY_PREP, "deltanet_wy_prep", 15)        \
    X(PF_WY_RECUR, "deltanet_wy_recur_tc", 11) X(PF_QSA_KEY, "qsa_indexer_prep_k_only", 12)            \
    X(PF_QSA_SCORE, "qsa_score_blocks_tc", 9) X(PF_QSA_TOPK, "qsa_topk_blocks", 6)                     \
    X(PF_FLASH, "gqa_flash_q4_sparse_tc", 14)

/* Replacement kernels in kernels/prefill_fast.ptx. */
#define PREFILL_FAST_KERNELS(X)                                                                        \
    X(PF_FAST_SCORES, "pf_scores") X(PF_FAST_SCORES_NARROW, "pf_scores_narrow")                        \
    X(PF_FAST_PROJECT, "pf_project") X(PF_FAST_PROJECT_SHORT, "pf_project_short")                      \
    X(PF_FAST_GATE_UP, "pf_gate_up") X(PF_FAST_DOWN, "pf_down") X(PF_FAST_CONV, "pf_conv_d1")          \
    X(PF_FAST_CONV_DILATED, "pf_conv_d3") X(PF_FAST_QSA_KEYS, "pf_qsa_keys")                           \
    X(PF_FAST_QSA_SCORE, "pf_qsa_score_64") X(PF_FAST_FLASH, "pf_flash") X(PF_FAST_FLASH_SHARED, "pf_flash_shared")

#define PREFILL_ENUM_REF(id, name, count) id,
#define PREFILL_ENUM_FAST(id, name) id,
enum PrefillReference { PREFILL_REFERENCE_KERNELS(PREFILL_ENUM_REF) PF_COUNT, PF_OTHER = PF_COUNT };
enum PrefillFast { PREFILL_FAST_KERNELS(PREFILL_ENUM_FAST) PF_FAST_COUNT };

/* Maps one reference prefill launch to an equivalent faster launch. Every
 * launch is issued before prefill_router_submit returns, so the engine may
 * copy or wait between launches without flushing. */
typedef struct PrefillRouter {
    uint32_t features;
    void *fast[PF_FAST_COUNT + 1];
    LaunchSink sink;
    void *context;
    /* The attention cache lives on another card, so reads should be shared. */
    bool remote_cache;
} PrefillRouter;

enum PrefillReference prefill_router_classify(const char *name);
const char *prefill_router_reference_name(enum PrefillReference kind);
const char *prefill_router_fast_name(enum PrefillFast kind);
/* Argument count of a reference kernel, or 0 when unknown. */
uint32_t prefill_router_arg_count(enum PrefillReference kind);

void prefill_router_init(PrefillRouter *router, uint32_t features, void *const *fast, LaunchSink sink,
                         void *context);
/* Issues `launch` or its replacement. Returns true when it was replaced. */
bool prefill_router_submit(const PrefillRouter *router, enum PrefillReference kind,
                           const KernelLaunch *launch);

#endif
