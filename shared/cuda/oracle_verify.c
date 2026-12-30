#include "oracle_verify.h"

unsigned oracle_input_count(unsigned generated_tokens)
{
    if (generated_tokens == 0) {
        return 0;
    }
    return generated_tokens - 1;
}

unsigned oracle_chunk_len(unsigned remaining, unsigned group)
{
    if (remaining == 0 || group == 0) {
        return 0;
    }
    if (remaining < group) {
        return remaining;
    }
    return group;
}

double oracle_tokens_per_sec(unsigned tokens, double elapsed_ms)
{
    if (tokens == 0 || elapsed_ms <= 0.0) {
        return 0.0;
    }
    return (tokens * 1000.0) / elapsed_ms;
}

double oracle_speedup(double serial_tok_s, double oracle_tok_s)
{
    if (serial_tok_s <= 0.0) {
        return 0.0;
    }
    return oracle_tok_s / serial_tok_s;
}

int oracle_clears_triple(double serial_tok_s, double oracle_tok_s)
{
    return oracle_speedup(serial_tok_s, oracle_tok_s) >= 3.0;
}
