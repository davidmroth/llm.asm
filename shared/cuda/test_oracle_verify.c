#include "oracle_verify.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void test_it_counts_teacher_forced_inputs_after_the_first_token(void)
{
    assert(oracle_input_count(0) == 0);
    assert(oracle_input_count(1) == 0);
    assert(oracle_input_count(64) == 63);
}

static void test_it_caps_the_last_verify_chunk_at_the_remaining_suffix(void)
{
    assert(oracle_chunk_len(0, 4) == 0);
    assert(oracle_chunk_len(7, 0) == 0);
    assert(oracle_chunk_len(7, 4) == 4);
    assert(oracle_chunk_len(3, 4) == 3);
}

static void test_it_requires_three_times_serial_speed_to_clear_the_ceiling(void)
{
    assert(oracle_tokens_per_sec(64, 2000.0) == 32.0);
    assert(oracle_speedup(20.0, 60.0) == 3.0);
    assert(oracle_clears_triple(20.0, 59.9) == 0);
    assert(oracle_clears_triple(20.0, 60.0) == 1);
}

extern unsigned oracle_replay(const unsigned *, unsigned, unsigned, unsigned, unsigned *);
extern unsigned engine_verify_chunk(const unsigned *, unsigned, unsigned, unsigned *);
extern unsigned long peer_bytes;

static unsigned batches;

unsigned record_forward(unsigned token, unsigned position, unsigned logits)
{
    assert(logits == 1);
    return token + position;
}

void record_prefill(const unsigned *tokens, unsigned position, unsigned count,
                    unsigned (*rows)[4])
{
    assert(count && count <= 9);
    batches++;
    for (unsigned row = 0; row < count; row++)
        rows[row][0] = tokens[row] + position + row;
}

int cuMemcpyDtoDAsync_v2(void *dest, const void *source, size_t size, void *stream)
{
    assert(stream == NULL);
    assert(size == 4 * sizeof(unsigned));
    memcpy(dest, source, size);
    return 0;
}

static void test_replay_uses_the_next_position_and_returns_every_row(unsigned width)
{
    const unsigned tokens[] = {248046, 198, 9, 0, 8, 5, 7, 4, 12, 17, 2};
    unsigned predictions[12] = { [11] = 99 };
    batches = 0;
    assert(oracle_replay(tokens, 4096, 11, width, predictions) == 11);
    assert(batches == (width ? (11 + width - 1) / width : 0));
    for (unsigned row = 0; row < 11; row++)
        assert(predictions[row] == tokens[row] + 4096 + row);
    assert(predictions[11] == 99);
}

static void test_rejects_bad_grants_without_accessing_buffers(void)
{
    assert(oracle_replay(NULL, 4096, 1, 10, NULL) == 0);
    assert(oracle_replay(NULL, 4096, 0, 4, NULL) == 0);
    assert(engine_verify_chunk(NULL, 4096, 0, NULL) == 0);
    assert(engine_verify_chunk(NULL, 4096, 10, NULL) == 0);
}

int main(void)
{
    test_it_counts_teacher_forced_inputs_after_the_first_token();
    test_it_caps_the_last_verify_chunk_at_the_remaining_suffix();
    test_it_requires_three_times_serial_speed_to_clear_the_ceiling();
    const unsigned widths[] = {0, 1, 3, 5, 7, 9};
    for (unsigned index = 0; index < sizeof(widths) / sizeof(widths[0]); index++)
        test_replay_uses_the_next_position_and_returns_every_row(widths[index]);
    peer_bytes = 4096;
    test_replay_uses_the_next_position_and_returns_every_row(9);
    test_rejects_bad_grants_without_accessing_buffers();
    puts("oracle replay positions, row stride, tail batches, grants and ABI ok");
    return 0;
}
