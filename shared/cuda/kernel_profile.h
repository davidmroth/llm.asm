#ifndef KERNEL_PROFILE_H
#define KERNEL_PROFILE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

enum { KERNEL_PROFILE_CARDS = 2, KERNEL_PROFILE_SPANS = 4096, KERNEL_PROFILE_ROWS = 512 };

/* GPU event sources. Every call returns 0 on success. */
typedef struct KernelProfileEvents {
    int (*create)(void **event);
    int (*record)(void *event, void *stream);
    int (*elapsed_ms)(float *ms, void *begin, void *end);
} KernelProfileEvents;

typedef struct KernelProfileRow {
    const char *name;
    uint32_t card;
    uint32_t grid_x;
    uint32_t grid_y;
    uint64_t launches;
    double total_ms;
} KernelProfileRow;

/* Starts a new profile that samples one token in `every`. Zero disables it. */
void kernel_profile_reset(const KernelProfileEvents *events, uint32_t every);
/* Returns whether launches of this token are timed. */
bool kernel_profile_begin_token(void);
void kernel_profile_begin_launch(uint32_t card, const char *name, uint32_t grid_x, uint32_t grid_y,
                                 void *stream);
void kernel_profile_end_launch(void);
/* Call after `card` has drained. */
void kernel_profile_collect(uint32_t card);

/* Rows sorted slowest first. Valid until the next reset or collect. */
const KernelProfileRow *kernel_profile_rows(uint32_t *count);
uint32_t kernel_profile_tokens(void);
/* Writes one JSON object per row, slowest first. */
void kernel_profile_write(FILE *out);
/* Writes totals for one prefill grant of `tokens` prompt tokens. */
void kernel_profile_write_totals(FILE *out, uint32_t tokens);

#endif
