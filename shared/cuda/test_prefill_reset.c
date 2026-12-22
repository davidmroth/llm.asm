/* Exercise the real prompt reset and two- and three-token PLE lookups. */
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern uint32_t g_cfg_eos;
extern uint64_t g_prev_tok1, g_prev_tok2;
extern const void *g_ple_base, *g_ple_table;
extern void prefill_zero_recurrent(void);
extern void host_lookup_ple_into(uint32_t token, float *embedding);

/* No device allocations in this test. */
void cuda_sync(void) {}
void cuda_memset_zero(void) { abort(); }
void cuda_htod_async(void) { abort(); }

enum { ROWS = 17, HEADS = 2, WIDTH = 4 };
static const struct {
    uint32_t magic, version, ngram, heads_per_ngram, heads, width, eos, reserved;
    uint64_t multipliers[3], padding, sizes[16], offsets[16];
} header = {
    .ngram = 3, .heads_per_ngram = 1, .heads = HEADS, .width = WIDTH,
    .multipliers = {1, 3, 5}, .sizes = {ROWS, ROWS}, .offsets = {0, ROWS}
};

static void test_replay_starts_with_fresh_embeddings(void) {
    uint16_t table[HEADS * ROWS][WIDTH] = {0};
    for (unsigned row = 0; row < HEADS * ROWS; ++row)
        table[row][0] = 0x3c00 + row;
    g_ple_base = &header;
    g_ple_table = table;
    g_cfg_eos = 248044;
    g_prev_tok1 = g_prev_tok2 = g_cfg_eos;

    float fresh[2][HEADS * WIDTH], replay[2][HEADS * WIDTH], scratch[HEADS * WIDTH];
    host_lookup_ple_into(100, fresh[0]);
    host_lookup_ple_into(101, fresh[1]);
    for (unsigned pos = 2; pos < 4096; ++pos)
        host_lookup_ple_into(100 + pos % 1000, scratch);
    assert(g_prev_tok1 == 195 && g_prev_tok2 == 194);

    prefill_zero_recurrent();
    host_lookup_ple_into(100, replay[0]);
    host_lookup_ple_into(101, replay[1]);
    assert(memcmp(fresh, replay, sizeof fresh) == 0);
}

int main(void) {
    test_replay_starts_with_fresh_embeddings();
    return 0;
}
