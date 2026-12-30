#ifndef ORACLE_VERIFY_H
#define ORACLE_VERIFY_H

/* Inputs consumed after the first generated token. */
unsigned oracle_input_count(unsigned generated_tokens);

/* Next teacher-forced chunk length for a remaining suffix. */
unsigned oracle_chunk_len(unsigned remaining, unsigned group);

double oracle_tokens_per_sec(unsigned tokens, double elapsed_ms);
double oracle_speedup(double serial_tok_s, double oracle_tok_s);
int oracle_clears_triple(double serial_tok_s, double oracle_tok_s);

#endif
