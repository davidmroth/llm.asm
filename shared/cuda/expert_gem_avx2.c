#define _POSIX_C_SOURCE 200809L
#include "expert_gem_avx2.h"

#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    Q4_GROUP = 32,
    Q4_MAX_BATCH = 8,
    Q4_MAX_OFFLOAD_TOKENS = 16,
    /* Conservative PCIe + host staging rate (10 GB/s => ~276 us per 2.76 MB expert).
     * Live measurements show 329-569 us/expert including staging, HtoD, and faults. */
    Q4_GPU_MISS_GBPS = 10
};

static inline __m256 unpack_q4_8(__m128i bytes, __m256i off8, __m256 scale) {
    __m256i ints = _mm256_sub_epi32(_mm256_cvtepu8_epi32(bytes), off8);
    return _mm256_mul_ps(_mm256_cvtepi32_ps(ints), scale);
}

static inline float hsum_m256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

static inline void accumulate_group(
    __m256 w0,
    __m256 w1,
    __m256 w2,
    __m256 w3,
    const float *const *x,
    uint32_t k,
    uint32_t n,
    __m256 *acc) {
    for (uint32_t t = 0; t < n; ++t) {
        const float *xt = x[t] + k;
        __m256 a = acc[t];
        a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt + 0), a);
        a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a);
        a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a);
        a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a);
        acc[t] = a;
    }
}

void q4_gemm_n_avx2(
    const uint8_t *wq,
    const uint16_t *ws,
    const float *const *x,
    float *const *y,
    uint32_t M,
    uint32_t K,
    uint32_t n) {
    if (!wq || !ws || !x || !y)
        return;
    if (M == 0 || K == 0 || (K & (Q4_GROUP - 1)) != 0)
        return;
    if (n == 0 || n > Q4_MAX_BATCH)
        return;

    const __m128i mask0f = _mm_set1_epi8(0x0f);
    const __m256i off8 = _mm256_set1_epi32(8);
    const uint32_t row_q = K >> 1;
    const uint32_t row_s = K >> 5;

    for (uint32_t m = 0; m < M; ++m) {
        __m256 acc[Q4_MAX_BATCH];
        for (uint32_t t = 0; t < n; ++t)
            acc[t] = _mm256_setzero_ps();

        const uint8_t *rq = wq + (size_t)m * row_q;
        const uint16_t *rs = ws + (size_t)m * row_s;

        for (uint32_t k = 0; k < K; k += Q4_GROUP) {
            __m256 vsc = _mm256_set1_ps(_cvtsh_ss(*rs++));
            __m128i raw = _mm_loadu_si128((const __m128i *)rq);
            rq += 16;

            __m128i lo = _mm_and_si128(raw, mask0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            __m128i b0 = _mm_unpacklo_epi8(lo, hi);
            __m128i b1 = _mm_unpackhi_epi8(lo, hi);

            __m256 w0 = unpack_q4_8(b0, off8, vsc);
            __m256 w1 = unpack_q4_8(_mm_srli_si128(b0, 8), off8, vsc);
            __m256 w2 = unpack_q4_8(b1, off8, vsc);
            __m256 w3 = unpack_q4_8(_mm_srli_si128(b1, 8), off8, vsc);

            accumulate_group(w0, w1, w2, w3, x, k, n, acc);
        }

        for (uint32_t t = 0; t < n; ++t)
            y[t][m] = hsum_m256(acc[t]);
    }
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint32_t expert_cpu_calibrate_cutoff(
    uint64_t bundle_bytes,
    uint32_t hidden,
    uint32_t inter,
    uint32_t workers) {
    if (bundle_bytes == 0 || hidden == 0 || inter == 0 || workers == 0)
        return 0;
    if ((hidden & (Q4_GROUP - 1)) != 0 || (inter & (Q4_GROUP - 1)) != 0)
        return 0;

    uint64_t gu_q = (uint64_t)(inter * 2) * (hidden >> 1);
    uint64_t gu_s = (uint64_t)(inter * 2) * (hidden >> 5) * 2;
    uint64_t dn_q = (uint64_t)hidden * (inter >> 1);
    uint64_t dn_s = (uint64_t)hidden * (inter >> 5) * 2;
    uint64_t min_bundle = gu_q + gu_s + dn_q + dn_s;
    if (bundle_bytes < min_bundle)
        return 0;

    size_t x_bytes = (size_t)hidden * sizeof(float);
    size_t a_bytes = (size_t)(inter * 2) * sizeof(float);
    uint8_t *buf = malloc((size_t)bundle_bytes);
    float *xbuf = malloc(x_bytes);
    float *abuf = malloc(a_bytes);
    if (!buf || !xbuf || !abuf) {
        free(buf);
        free(xbuf);
        free(abuf);
        return 0;
    }

    /* Prefault all buffers so calibration reflects steady-state RAM, not cold page faults. */
    memset(buf, 0x3c, (size_t)bundle_bytes);
    memset(xbuf, 0, x_bytes);
    memset(abuf, 0, a_bytes);

    const uint8_t *gu_wq = buf;
    const uint16_t *gu_ws = (const uint16_t *)(buf + gu_q);
    const uint8_t *dn_wq = buf + gu_q + gu_s;
    const uint16_t *dn_ws = (const uint16_t *)(dn_wq + dn_q);
    const float *xs[1] = {xbuf};
    float *ys[1] = {abuf};
    const float *as[1] = {abuf};
    float *os[1] = {xbuf};

    /* Warmup pass */
    q4_gemm_n_avx2(gu_wq, gu_ws, xs, ys, inter * 2, hidden, 1);
    q4_gemm_n_avx2(dn_wq, dn_ws, as, os, hidden, inter, 1);

    const uint32_t iters = 4;
    uint64_t t0 = monotonic_ns();
    for (uint32_t i = 0; i < iters; ++i) {
        q4_gemm_n_avx2(gu_wq, gu_ws, xs, ys, inter * 2, hidden, 1);
        q4_gemm_n_avx2(dn_wq, dn_ws, as, os, hidden, inter, 1);
    }
    uint64_t avg_1t_ns = (monotonic_ns() - t0) / iters;

    free(buf);
    free(xbuf);
    free(abuf);

    if (avg_1t_ns == 0)
        avg_1t_ns = 1;

    /* Approximate an 8-token batch across `workers` using measured ~0.375x
     * scaling factor (accounts for FMA compute + DRAM contention). */
    uint64_t eff_n8_ns = (avg_1t_ns * 8ULL) / (workers * 3ULL);
    if (eff_n8_ns == 0)
        eff_n8_ns = 1;

    uint64_t link_ns = bundle_bytes / Q4_GPU_MISS_GBPS;
    if (link_ns < 10000)
        return 0; /* Too small to amortize host download + worker wake overhead */
    uint64_t batches = link_ns / eff_n8_ns;
    uint64_t cutoff = 0;
    if (batches > 0) {
        cutoff = batches * Q4_MAX_BATCH;
    } else if (avg_1t_ns / workers < link_ns) {
        /* Still worthwhile for single-token / very light misses */
        cutoff = 4;
    }
    if (cutoff > Q4_MAX_OFFLOAD_TOKENS)
        cutoff = Q4_MAX_OFFLOAD_TOKENS;

    fprintf(stderr,
            "[cpu] offload workers=%u avg_1t_us=%.0f eff_n8_us=%.0f link_us=%.0f cutoff=%lu\n",
            workers,
            (double)avg_1t_ns / 1000.0,
            (double)eff_n8_ns / 1000.0,
            (double)link_ns / 1000.0,
            (unsigned long)cutoff);
    return (uint32_t)cutoff;
}
