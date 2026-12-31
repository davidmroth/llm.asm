#ifndef PREFILL_MATH_H
#define PREFILL_MATH_H

#include <stdbool.h>

/* Connects the prefill speedups and profiler to the engine. */
void prefill_math_register(unsigned card, const char *name, void *function);
void prefill_math_load_card(unsigned card, const char *ptx);
void prefill_math_begin(bool supported, bool may_profile);
/* Called after `device` drained. */
void prefill_math_drained(unsigned device);
void prefill_math_end(unsigned tokens);

#endif
