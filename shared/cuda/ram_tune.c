#define _POSIX_C_SOURCE 200809L
#include "ram_tune.h"

#include <stdlib.h>

extern uint32_t g_ram_decay_interval;
extern uint32_t g_ram_prefetch_cap;
extern uint32_t g_ram_lookahead;
extern uint32_t g_ram_heat_min;

uint32_t ram_tune_parse(const char *text, uint32_t fallback, uint32_t min, uint32_t max)
{
    char *end = NULL;
    unsigned long value;

    if (!text || !text[0] || min > max)
        return fallback;
    value = strtoul(text, &end, 10);
    if (end == text || *end != '\0' || value < min || value > max)
        return fallback;
    return (uint32_t)value;
}

static uint32_t ram_tune_env(const char *name, uint32_t fallback, uint32_t min, uint32_t max)
{
    return ram_tune_parse(getenv(name), fallback, min, max);
}

void ram_tune_load(void)
{
    g_ram_decay_interval = ram_tune_env(
        "ASM_RAM_DECAY_INTERVAL", RAM_TUNE_DECAY_DEFAULT, 1, RAM_TUNE_DECAY_MAX);
    g_ram_prefetch_cap = ram_tune_env(
        "ASM_RAM_PREFETCH_CAP", RAM_TUNE_CAP_DEFAULT, 1, RAM_TUNE_CAP_MAX);
    g_ram_lookahead = ram_tune_env(
        "ASM_RAM_LOOKAHEAD", RAM_TUNE_LOOKAHEAD_DEFAULT, 1, RAM_TUNE_LOOKAHEAD_MAX);
    g_ram_heat_min = ram_tune_env(
        "ASM_RAM_HEAT_MIN", RAM_TUNE_HEAT_DEFAULT, 1, RAM_TUNE_HEAT_MAX);
}
