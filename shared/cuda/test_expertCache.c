/* Lock down expert usage-table persistence across process restarts. */
#define _POSIX_C_SOURCE 200809L
#include "expertCache.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { LAYERS = 2, EXPERTS = 4, KEYS = LAYERS * EXPERTS };

uint32_t *g_ram_heat;
uint32_t *g_ram_heat_age;
uint8_t g_ram_ready = 1;
uint8_t *g_freq_table;
uint32_t g_freq_accesses;
uint64_t g_expert_cache_total = KEYS;
uint32_t g_cfg_nlayers = LAYERS;
uint32_t g_cfg_nexp = EXPERTS;
uint64_t g_model_size = 123456789ULL;
uint8_t g_dual_gpu = 0;

static uint32_t heat_mem[KEYS];
static uint32_t age_mem[LAYERS];
static uint8_t freq_gpu0[KEYS];
static uint8_t freq_gpu1[KEYS];
static char model_path[64];
static char store_path[256];

static void reset_live_tables(void)
{
    memset(heat_mem, 0, sizeof(heat_mem));
    memset(age_mem, 0, sizeof(age_mem));
    memset(freq_gpu0, 0, sizeof(freq_gpu0));
    memset(freq_gpu1, 0, sizeof(freq_gpu1));
    g_ram_heat = heat_mem;
    g_ram_heat_age = age_mem;
    g_freq_table = freq_gpu0;
    g_freq_accesses = 0;
    g_ram_ready = 1;
    g_dual_gpu = 0;
    g_model_size = 123456789ULL;
}

static void fill_live_tables(void)
{
    unsigned i;

    for (i = 0; i < KEYS; ++i) {
        heat_mem[i] = 10u + i;
        freq_gpu0[i] = (uint8_t)(3u + i);
        freq_gpu1[i] = (uint8_t)(20u + i);
    }
    age_mem[0] = 7;
    age_mem[1] = 9;
    g_freq_accesses = 11;
}

static void bind_temp_model(void)
{
    int fd;

    strcpy(model_path, "/tmp/expertCache-model-XXXXXX");
    fd = mkstemp(model_path);
    assert(fd >= 0);
    close(fd);
    snprintf(store_path, sizeof(store_path), "%s.expertCache", model_path);
    unlink(store_path);
    expertCache_bind(model_path);
}

static void cleanup_temp_model(void)
{
    unlink(store_path);
    unlink(model_path);
}

static void test_it_loads_saved_heat_after_restart(void)
{
    reset_live_tables();
    bind_temp_model();
    fill_live_tables();
    expertCache_restore_current();
    expertCache_save();

    reset_live_tables();
    expertCache_bind(model_path);
    expertCache_restore_current();
    assert(heat_mem[0] == 10);
    assert(heat_mem[7] == 17);
    assert(age_mem[0] == 7);
    assert(age_mem[1] == 9);
    assert(freq_gpu0[0] == 3);
    assert(freq_gpu0[7] == 10);
    cleanup_temp_model();
}

static void test_it_rejects_a_table_from_a_different_model_size(void)
{
    reset_live_tables();
    bind_temp_model();
    fill_live_tables();
    expertCache_restore_current();
    expertCache_save();

    reset_live_tables();
    g_model_size = 42;
    expertCache_bind(model_path);
    expertCache_restore_current();
    assert(heat_mem[0] == 0);
    assert(freq_gpu0[0] == 0);
    cleanup_temp_model();
}

static void test_it_leaves_tables_unchanged_when_the_file_is_missing(void)
{
    reset_live_tables();
    bind_temp_model();
    fill_live_tables();
    expertCache_restore_current();
    assert(heat_mem[0] == 10);
    assert(freq_gpu0[1] == 4);
    cleanup_temp_model();
}

static void test_it_saves_both_gpu_frequency_tables(void)
{
    reset_live_tables();
    g_dual_gpu = 1;
    bind_temp_model();
    fill_live_tables();
    expertCache_restore_current();
    g_freq_table = freq_gpu1;
    g_freq_accesses = 13;
    expertCache_restore_current();
    expertCache_save();

    reset_live_tables();
    g_dual_gpu = 1;
    expertCache_bind(model_path);
    expertCache_restore_current();
    assert(freq_gpu0[2] == 5);
    g_freq_table = freq_gpu1;
    expertCache_restore_current();
    assert(freq_gpu1[2] == 22);
    cleanup_temp_model();
}

static void test_it_restores_gpu1_frequency_after_a_park(void)
{
    reset_live_tables();
    g_dual_gpu = 1;
    bind_temp_model();
    fill_live_tables();
    expertCache_restore_current();
    g_freq_table = freq_gpu1;
    g_freq_accesses = 13;
    expertCache_restore_current();
    expertCache_save();

    expertCache_forget_gpu(1);
    memset(freq_gpu1, 0, sizeof(freq_gpu1));
    expertCache_prepare_restore_gpu(1);
    expertCache_restore_current();
    assert(freq_gpu1[2] == 22);
    cleanup_temp_model();
}

static void test_it_rejects_a_truncated_file(void)
{
    FILE *file;

    reset_live_tables();
    bind_temp_model();
    fill_live_tables();
    expertCache_restore_current();
    expertCache_save();
    file = fopen(store_path, "wb");
    assert(file);
    fwrite("ASMEXPC1", 1, 8, file);
    fclose(file);

    reset_live_tables();
    expertCache_bind(model_path);
    expertCache_restore_current();
    assert(heat_mem[3] == 0);
    cleanup_temp_model();
}

int main(void)
{
    test_it_loads_saved_heat_after_restart();
    test_it_rejects_a_table_from_a_different_model_size();
    test_it_leaves_tables_unchanged_when_the_file_is_missing();
    test_it_saves_both_gpu_frequency_tables();
    test_it_restores_gpu1_frequency_after_a_park();
    test_it_rejects_a_truncated_file();
    puts("expertCache persist ok");
    return 0;
}
