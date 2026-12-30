#include "ple_parallel.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern float fp16_to_f32_scalar(uint16_t bits);
extern void host_lookup_ple_into(uint32_t token, float *embedding);
extern uint64_t g_prev_tok1, g_prev_tok2;
extern const void *g_ple_base, *g_ple_table;

/* Unused CUDA/engine symbols referenced by memory_manager.o / ple.o. */
void cuda_sync(void) {}
void cuda_memset_zero(void) { abort(); }
void cuda_htod_async(void) { abort(); }

enum {
    TEST_HEADS = 16,
    TEST_PER_NGRAM = 8,
    TEST_HEAD_DIM = 16,
    TEST_HIDDEN = TEST_HEADS * TEST_HEAD_DIM,
    TEST_ROWS_PER_HEAD = 37,
};

typedef struct TestPleHeader {
    uint32_t magic, version, ngram, heads_per_ngram, heads, width, eos, reserved;
    uint64_t multipliers[3], pad;
    uint64_t sizes[16];
    uint64_t offsets[16];
    uint64_t table_off;
} TestPleHeader;

static TestPleHeader make_header(void) {
    TestPleHeader h;
    memset(&h, 0, sizeof(h));
    h.magic = 0x34454C50u;
    h.version = 1;
    h.ngram = 3;
    h.heads_per_ngram = TEST_PER_NGRAM;
    h.heads = TEST_HEADS;
    h.width = TEST_HEAD_DIM;
    h.eos = 248044;
    h.multipliers[0] = 0x9e3779b97f4a7c15ull;
    h.multipliers[1] = 0xbf58476d1ce4e5b9ull;
    h.multipliers[2] = 0x94d049bb133111ebull;
    for (uint32_t i = 0; i < TEST_HEADS; ++i) {
        h.sizes[i] = TEST_ROWS_PER_HEAD + (i % 5);
        h.offsets[i] = (i == 0) ? 0 : (h.offsets[i - 1] + h.sizes[i - 1]);
    }
    return h;
}

static uint16_t *make_table(const TestPleHeader *h) {
    uint64_t total_rows = h->offsets[TEST_HEADS - 1] + h->sizes[TEST_HEADS - 1];
    uint16_t *table = calloc(total_rows * TEST_HEAD_DIM, sizeof(uint16_t));
    assert(table != NULL);
    for (uint64_t r = 0; r < total_rows; ++r) {
        for (uint32_t d = 0; d < TEST_HEAD_DIM; ++d) {
            /* Include zeros, negatives, subnormals, and normal FP16 values. */
            uint16_t v = (uint16_t)((r * 131u + d * 17u) & 0x7BFFu);
            if ((r + d) % 7 == 0) {
                v |= 0x8000u;
            }
            if ((r + d) % 19 == 0) {
                v = 0x8000u; /* -0.0 -> must flush to +0.0 */
            }
            if ((r + d) % 23 == 0) {
                v = 0x0003u; /* subnormal -> must flush to +0.0 */
            }
            table[r * TEST_HEAD_DIM + d] = v;
        }
    }
    return table;
}

static void test_it_matches_asm_fp16_conversion_for_all_65536_values(void) {
    for (uint32_t bits = 0; bits < 65536u; ++bits) {
        float expected = fp16_to_f32_scalar((uint16_t)bits);
        float actual = ple_fp16_to_f32((uint16_t)bits);
        uint32_t eb = 0, ab = 0;
        memcpy(&eb, &expected, sizeof(eb));
        memcpy(&ab, &actual, sizeof(ab));
        assert(eb == ab);
    }
}

static void run_parity_case(
    const TestPleHeader *hdr,
    const uint16_t *table,
    uint32_t count,
    uint32_t threads
) {
    uint32_t *tokens = malloc(count * sizeof(uint32_t));
    float *serial_out = calloc((size_t)count * TEST_HIDDEN, sizeof(float));
    float *parallel_out = calloc((size_t)count * TEST_HIDDEN, sizeof(float));
    assert(tokens && serial_out && parallel_out);

    for (uint32_t i = 0; i < count; ++i) {
        tokens[i] = 1000u + (i * 73u) % 50000u;
    }

    g_ple_base = hdr;
    g_ple_table = table;

    g_prev_tok1 = 248044;
    g_prev_tok2 = 248044;
    for (uint32_t i = 0; i < count; ++i) {
        host_lookup_ple_into(tokens[i], serial_out + (size_t)i * TEST_HIDDEN);
    }
    uint64_t serial_p1 = g_prev_tok1;
    uint64_t serial_p2 = g_prev_tok2;

    ple_stage_set_threads(threads);
    g_prev_tok1 = 248044;
    g_prev_tok2 = 248044;
    ple_stage_batch(tokens, count, parallel_out, TEST_HIDDEN);

    assert(g_prev_tok1 == serial_p1);
    assert(g_prev_tok2 == serial_p2);
    assert(memcmp(serial_out, parallel_out, (size_t)count * TEST_HIDDEN * sizeof(float)) == 0);

    free(tokens);
    free(serial_out);
    free(parallel_out);
}

static void test_it_matches_serial_lookup_across_lengths_and_thread_counts(void) {
    TestPleHeader hdr = make_header();
    uint16_t *table = make_table(&hdr);

    const uint32_t lengths[] = {1, 2, 3, 7, 16, 65, 257};
    const uint32_t thread_counts[] = {1, 2, 8, 16};
    for (size_t ti = 0; ti < sizeof(thread_counts) / sizeof(thread_counts[0]); ++ti) {
        for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); ++li) {
            run_parity_case(&hdr, table, lengths[li], thread_counts[ti]);
        }
    }

    free(table);
}

static void test_it_preserves_history_across_chained_batches(void) {
    TestPleHeader hdr = make_header();
    uint16_t *table = make_table(&hdr);

    enum { TOTAL = 50, FIRST = 19, SECOND = 1, THIRD = 30 };
    uint32_t tokens[TOTAL];
    for (uint32_t i = 0; i < TOTAL; ++i) {
        tokens[i] = 42u + i * 97u;
    }

    float serial_out[TOTAL * TEST_HIDDEN];
    float chained_out[TOTAL * TEST_HIDDEN];
    memset(serial_out, 0, sizeof(serial_out));
    memset(chained_out, 0, sizeof(chained_out));

    g_ple_base = &hdr;
    g_ple_table = table;
    g_prev_tok1 = 999;
    g_prev_tok2 = 888;
    for (uint32_t i = 0; i < TOTAL; ++i) {
        host_lookup_ple_into(tokens[i], serial_out + (size_t)i * TEST_HIDDEN);
    }

    ple_stage_set_threads(8);
    g_prev_tok1 = 999;
    g_prev_tok2 = 888;
    ple_stage_batch(tokens, FIRST, chained_out, TEST_HIDDEN);
    ple_stage_batch(tokens + FIRST, SECOND, chained_out + (size_t)FIRST * TEST_HIDDEN, TEST_HIDDEN);
    ple_stage_batch(
        tokens + FIRST + SECOND,
        THIRD,
        chained_out + (size_t)(FIRST + SECOND) * TEST_HIDDEN,
        TEST_HIDDEN
    );

    assert(memcmp(serial_out, chained_out, sizeof(serial_out)) == 0);
    free(table);
}

static void test_it_handles_null_zero_and_invalid_headers_safely(void) {
    TestPleHeader hdr = make_header();
    uint16_t *table = make_table(&hdr);
    uint32_t tok = 5;
    float out[TEST_HIDDEN];
    memset(out, 0, sizeof(out));

    ple_timing_reset();
    g_ple_base = NULL;
    g_ple_table = table;
    ple_stage_batch(&tok, 1, out, TEST_HIDDEN);

    g_ple_base = &hdr;
    ple_stage_batch(&tok, 0, out, TEST_HIDDEN);

    PleTiming timing;
    ple_timing_snapshot(&timing);
    assert(timing.calls == 0);
    assert(timing.tokens == 0);

    free(table);
}

static void test_it_falls_back_to_serial_lookup_for_unmodeled_headers(void) {
    TestPleHeader hdr = make_header();
    uint16_t *table = make_table(&hdr);
    hdr.heads_per_ngram = TEST_HEADS + 1;
    uint32_t tokens[2] = {5, 9};
    float expected[2 * TEST_HIDDEN];
    float actual[2 * TEST_HIDDEN];

    g_ple_base = &hdr;
    g_ple_table = table;
    g_prev_tok1 = 3;
    g_prev_tok2 = 4;
    host_lookup_ple_into(tokens[0], expected);
    host_lookup_ple_into(tokens[1], expected + TEST_HIDDEN);

    g_prev_tok1 = 3;
    g_prev_tok2 = 4;
    ple_stage_batch(tokens, 2, actual, TEST_HIDDEN);
    assert(memcmp(expected, actual, sizeof(expected)) == 0);
    assert(g_prev_tok1 == 9 && g_prev_tok2 == 5);
    free(table);
}

static void test_it_records_timing_and_resets_cleanly(void) {
    TestPleHeader hdr = make_header();
    uint16_t *table = make_table(&hdr);
    uint32_t tokens[32];
    for (uint32_t i = 0; i < 32; ++i) {
        tokens[i] = i + 1;
    }
    float out[32 * TEST_HIDDEN];

    g_ple_base = &hdr;
    g_ple_table = table;
    g_prev_tok1 = g_prev_tok2 = 248044;

    ple_timing_reset();
    ple_stage_set_threads(4);
    ple_stage_batch(tokens, 32, out, TEST_HIDDEN);

    PleTiming t;
    ple_timing_snapshot(&t);
    assert(t.calls == 1);
    assert(t.tokens == 32);
    assert(t.wall_ns > 0);
    assert(t.threads == 4);

    ple_timing_reset();
    ple_timing_snapshot(&t);
    assert(t.calls == 0);
    assert(t.tokens == 0);
    assert(t.wall_ns == 0);

    free(table);
}

int main(void) {
    test_it_matches_asm_fp16_conversion_for_all_65536_values();
    test_it_matches_serial_lookup_across_lengths_and_thread_counts();
    test_it_preserves_history_across_chained_batches();
    test_it_handles_null_zero_and_invalid_headers_safely();
    test_it_falls_back_to_serial_lookup_for_unmodeled_headers();
    test_it_records_timing_and_resets_cleanly();
    ple_stage_shutdown();
    puts("test_ple_parallel: OK");
    return 0;
}
