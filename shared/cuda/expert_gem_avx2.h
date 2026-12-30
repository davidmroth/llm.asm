#ifndef SHARED_CUDA_EXPERT_GEM_AVX2_H
#define SHARED_CUDA_EXPERT_GEM_AVX2_H

#include <stdint.h>

/**
 * Compute batched Q4_0 matrix-vector products for 1..8 tokens sharing one
 * pass over the quantized weights.
 *
 * Layout matches expert_gem.asm: K must be a multiple of 32, wq rows are
 * K/2 bytes of packed 4-bit nibbles (offset by -8), and ws rows are K/16
 * bytes of IEEE-754 fp16 scales (one scale per 32-element block).
 */
void q4_gemm_n_avx2(
    const uint8_t *wq,
    const uint16_t *ws,
    const float *const *x,
    float *const *y,
    uint32_t M,
    uint32_t K,
    uint32_t n);

/**
 * Calibrate the maximum token count per missed expert to offload to the CPU
 * worker pool. Returns 0 if allocation fails or CPU offload is not worthwhile;
 * otherwise returns a cutoff in [1, 16] tokens (at most two 8-token batches).
 */
uint32_t expert_cpu_calibrate_cutoff(
    uint64_t bundle_bytes,
    uint32_t hidden,
    uint32_t inter,
    uint32_t workers);

#endif
