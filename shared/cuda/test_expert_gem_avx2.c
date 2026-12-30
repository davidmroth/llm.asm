#include "expert_gem_avx2.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

static void ref_q4_gemm(
    const uint8_t *wq,
    const uint16_t *ws,
    const float *const *x,
    float *const *y,
    uint32_t M,
    uint32_t K,
    uint32_t n) {
    for (uint32_t m = 0; m < M; ++m) {
        const uint8_t *rq = wq + (size_t)m * (K >> 1);
        const uint16_t *rs = ws + (size_t)m * (K >> 5);
        for (uint32_t t = 0; t < n; ++t) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; k += 32) {
                float sc = fp16_to_fp32(rs[k >> 5]);
                for (uint32_t i = 0; i < 16; ++i) {
                    uint8_t byte = rq[(k >> 1) + i];
                    int q_lo = (int)(byte & 0x0f) - 8;
                    int q_hi = (int)(byte >> 4) - 8;
                    acc += ((float)q_lo * sc) * x[t][k + 2 * i];
                    acc += ((float)q_hi * sc) * x[t][k + 2 * i + 1];
                }
            }
            y[t][m] = acc;
        }
    }
}

static uint32_t lcg_next(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

static void test_matches_reference(uint32_t M, uint32_t K, uint32_t n) {
    uint32_t rng = 0x12345678u ^ (M * 31u + K * 17u + n);
    size_t nq = (size_t)M * (K >> 1);
    size_t ns = (size_t)M * (K >> 5);
    uint8_t *wq = malloc(nq);
    uint16_t *ws = malloc(ns * sizeof(uint16_t));
    assert(wq && ws);

    for (size_t i = 0; i < nq; ++i)
        wq[i] = (uint8_t)(lcg_next(&rng) >> 24);

    static const uint16_t scales[] = {
        0x3400u, /* 0.25 */
        0xb800u, /* -0.5 */
        0x2e66u, /* ~0.1 */
        0xbc00u, /* -1.0 */
        0x0000u, /* 0.0 */
        0x3800u  /* 0.5 */
    };
    for (size_t i = 0; i < ns; ++i)
        ws[i] = scales[lcg_next(&rng) % (sizeof(scales) / sizeof(scales[0]))];

    float *xs[8], *y_got[8], *y_ref[8];
    for (uint32_t t = 0; t < n; ++t) {
        xs[t] = malloc((size_t)K * sizeof(float));
        y_got[t] = calloc(M, sizeof(float));
        y_ref[t] = calloc(M, sizeof(float));
        assert(xs[t] && y_got[t] && y_ref[t]);
        for (uint32_t k = 0; k < K; ++k)
            xs[t][k] = ((float)(int32_t)(lcg_next(&rng) & 0xfffu) - 2048.0f) / 1024.0f;
    }

    q4_gemm_n_avx2(wq, ws, (const float *const *)xs, y_got, M, K, n);
    ref_q4_gemm(wq, ws, (const float *const *)xs, y_ref, M, K, n);

    float max_err = 0.0f;
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t m = 0; m < M; ++m) {
            float err = fabsf(y_got[t][m] - y_ref[t][m]);
            if (err > max_err)
                max_err = err;
        }
        free(xs[t]);
        free(y_got[t]);
        free(y_ref[t]);
    }
    free(wq);
    free(ws);
    assert(max_err < 1e-3f);
    printf("gem_avx2 M=%u K=%u n=%u max_err=%.2e ok\n", M, K, n, max_err);
}

static void test_rejects_invalid_args(void) {
    uint8_t wq[16] = {0};
    uint16_t ws[1] = {0x3c00u};
    float xbuf[32] = {0};
    float ybuf[1] = {42.0f};
    const float *x[1] = {xbuf};
    float *y[1] = {ybuf};

    q4_gemm_n_avx2(wq, ws, x, y, 1, 31, 1); /* K not multiple of 32 */
    assert(ybuf[0] == 42.0f);
    q4_gemm_n_avx2(wq, ws, x, y, 1, 32, 0); /* n == 0 */
    assert(ybuf[0] == 42.0f);
    q4_gemm_n_avx2(wq, ws, x, y, 1, 32, 9); /* n > 8 */
    assert(ybuf[0] == 42.0f);
    q4_gemm_n_avx2(wq, ws, x, y, 0, 32, 1); /* M == 0 */
    assert(ybuf[0] == 42.0f);
    q4_gemm_n_avx2(NULL, ws, x, y, 1, 32, 1);
    assert(ybuf[0] == 42.0f);
    printf("gem_avx2 invalid_args ok\n");
}

static void test_calibrate_cutoff(void) {
    assert(expert_cpu_calibrate_cutoff(0, 2560, 640, 16) == 0);
    assert(expert_cpu_calibrate_cutoff(1024, 2560, 640, 16) == 0);
    assert(expert_cpu_calibrate_cutoff(2764800ULL, 2560, 640, 0) == 0);
    assert(expert_cpu_calibrate_cutoff(2764800ULL, 2559, 640, 16) == 0);
    uint32_t cutoff = expert_cpu_calibrate_cutoff(2764800ULL, 2560, 640, 16);
    assert(cutoff <= 16);
    printf("gem_avx2 calibrate cutoff=%u ok\n", cutoff);
}

int main(void) {
    test_rejects_invalid_args();
    test_calibrate_cutoff();
    for (uint32_t n = 1; n <= 8; n = (n == 1 ? 2 : n * 2)) {
        test_matches_reference(17, 64, n);
        test_matches_reference(640, 2560, n);
        test_matches_reference(2560, 640, n);
    }
    test_matches_reference(33, 96, 3);
    test_matches_reference(15, 128, 7);
    return 0;
}
