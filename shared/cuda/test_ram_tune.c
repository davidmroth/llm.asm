#define _POSIX_C_SOURCE 200809L
#include "ram_tune.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

uint32_t g_ram_decay_interval;
uint32_t g_ram_prefetch_cap;
uint32_t g_ram_lookahead;
uint32_t g_ram_heat_min;

static void test_it_keeps_the_fallback_when_text_is_missing_or_invalid(void)
{
    assert(ram_tune_parse(NULL, 64, 1, 4096) == 64);
    assert(ram_tune_parse("", 64, 1, 4096) == 64);
    assert(ram_tune_parse("nope", 64, 1, 4096) == 64);
    assert(ram_tune_parse("32x", 64, 1, 4096) == 64);
    assert(ram_tune_parse("0", 64, 1, 4096) == 64);
    assert(ram_tune_parse("5000", 64, 1, 4096) == 64);
}

static void test_it_accepts_an_in_range_unsigned_knob(void)
{
    assert(ram_tune_parse("32", 64, 1, 4096) == 32);
    assert(ram_tune_parse("8", 64, 1, 512) == 8);
}

static void test_it_loads_defaults_when_the_environment_is_empty(void)
{
    unsetenv("ASM_RAM_DECAY_INTERVAL");
    unsetenv("ASM_RAM_PREFETCH_CAP");
    unsetenv("ASM_RAM_LOOKAHEAD");
    unsetenv("ASM_RAM_HEAT_MIN");
    ram_tune_load();
    assert(g_ram_decay_interval == RAM_TUNE_DECAY_DEFAULT);
    assert(g_ram_prefetch_cap == RAM_TUNE_CAP_DEFAULT);
    assert(g_ram_lookahead == RAM_TUNE_LOOKAHEAD_DEFAULT);
    assert(g_ram_heat_min == RAM_TUNE_HEAT_DEFAULT);
}

static void test_it_loads_sweep_values_from_the_environment(void)
{
    setenv("ASM_RAM_DECAY_INTERVAL", "128", 1);
    setenv("ASM_RAM_PREFETCH_CAP", "16", 1);
    setenv("ASM_RAM_LOOKAHEAD", "4", 1);
    setenv("ASM_RAM_HEAT_MIN", "2", 1);
    ram_tune_load();
    assert(g_ram_decay_interval == 128);
    assert(g_ram_prefetch_cap == 16);
    assert(g_ram_lookahead == 4);
    assert(g_ram_heat_min == 2);
}

int main(void)
{
    test_it_keeps_the_fallback_when_text_is_missing_or_invalid();
    test_it_accepts_an_in_range_unsigned_knob();
    test_it_loads_defaults_when_the_environment_is_empty();
    test_it_loads_sweep_values_from_the_environment();
    puts("ram tune knobs ok");
    return 0;
}
