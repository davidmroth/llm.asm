#ifndef RAM_TUNE_H
#define RAM_TUNE_H

#include <stdint.h>

enum {
    RAM_TUNE_DECAY_DEFAULT = 64,
    RAM_TUNE_CAP_DEFAULT = 64,
    RAM_TUNE_LOOKAHEAD_DEFAULT = 1,
    RAM_TUNE_HEAT_DEFAULT = 1,
    RAM_TUNE_DECAY_MAX = 4096,
    RAM_TUNE_CAP_MAX = 512,
    RAM_TUNE_LOOKAHEAD_MAX = 8,
    RAM_TUNE_HEAT_MAX = 1024
};

/* Parse one unsigned knob. Invalid or empty text keeps fallback. */
uint32_t ram_tune_parse(const char *text, uint32_t fallback, uint32_t min, uint32_t max);

/* Load decode prefetch knobs from the process environment. */
void ram_tune_load(void);

#endif
