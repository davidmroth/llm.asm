/* Public Prefill interface: grant cap, consume count, and empty input. */
#include <assert.h>
#include <stdint.h>

enum { CAPACITY = 64 };

uint64_t g_pf_capacity = CAPACITY;

static unsigned last_start;
static unsigned last_length;
static unsigned calls;
static unsigned group_returns;

extern unsigned prefill_max_grant(void);
extern unsigned prefill_consume(uint32_t *tokens, unsigned start, unsigned available);
extern unsigned prefill_chunk_limit_for(unsigned prompt_tokens);

#ifdef PREFILL_PAIR
unsigned engine_prefill_group(uint32_t *tokens, unsigned start, unsigned length) {
    (void)tokens;
    last_start = start;
    last_length = length;
    ++calls;
    if (group_returns && group_returns < length)
        return group_returns;
    return length;
}
#else
void engine_prefill_chunk(uint32_t *tokens, unsigned start, unsigned length) {
    (void)tokens;
    last_start = start;
    last_length = length;
    ++calls;
}
#endif

static void reset_engine(void) {
    last_start = 0;
    last_length = 0;
    calls = 0;
    group_returns = 0;
}

static void test_chunk_limit_follows_the_prompt(void) {
    assert(prefill_chunk_limit_for(1) == 4096);
    assert(prefill_chunk_limit_for(4096) == 4096);
    assert(prefill_chunk_limit_for(4097) == 4097);
    assert(prefill_chunk_limit_for(8192) == 8192);
    assert(prefill_chunk_limit_for(8193) == 8192);
}

static void test_max_grant_covers_one_schedule(void) {
#ifdef PREFILL_WIDE
    assert(prefill_max_grant() == 4 * CAPACITY);
#elif defined(PREFILL_PAIR)
    assert(prefill_max_grant() == 2 * CAPACITY);
#else
    assert(prefill_max_grant() == CAPACITY);
#endif
}

static void test_empty_grant_does_not_run_the_engine(void) {
    uint32_t tokens[1] = {7};
    reset_engine();
    assert(prefill_consume(tokens, 12, 0) == 0);
    assert(calls == 0);
}

static void test_zero_capacity_does_not_run_the_engine(void) {
    uint32_t tokens[1] = {7};
    reset_engine();
    g_pf_capacity = 0;
    assert(prefill_max_grant() == 0);
    assert(prefill_consume(tokens, 12, 8) == 0);
    assert(calls == 0);
    g_pf_capacity = CAPACITY;
}

static void test_consume_caps_the_grant(void) {
    uint32_t tokens[4] = {1, 2, 3, 4};
    unsigned grant = prefill_max_grant();
    reset_engine();
    assert(prefill_consume(tokens, 40, grant + 5) == grant);
    assert(calls == 1);
    assert(last_start == 40);
    assert(last_length == grant);
}

static void test_consume_returns_the_engine_count(void) {
    uint32_t tokens[4] = {1, 2, 3, 4};
    reset_engine();
#ifdef PREFILL_PAIR
    group_returns = CAPACITY;
    assert(prefill_consume(tokens, 8, 2 * CAPACITY) == CAPACITY);
    assert(last_length == 2 * CAPACITY);
#else
    assert(prefill_consume(tokens, 8, 16) == 16);
    assert(last_length == 16);
#endif
    assert(calls == 1);
    assert(last_start == 8);
}

int main(void) {
    test_chunk_limit_follows_the_prompt();
    test_max_grant_covers_one_schedule();
    test_empty_grant_does_not_run_the_engine();
    test_zero_capacity_does_not_run_the_engine();
    test_consume_caps_the_grant();
    test_consume_returns_the_engine_count();
    return 0;
}
