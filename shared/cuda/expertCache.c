/* Persist expert heat and TinyLFU frequency tables across restarts.
 * The live counters stay owned by expert_ram.asm and expert_cache.asm.
 * This module only binds a model file, loads a matching snapshot, and
 * writes that snapshot atomically. */
#define _POSIX_C_SOURCE 200809L
#include "expertCache.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    EXPERT_CACHE_VERSION = 1,
    EXPERT_CACHE_MAX_GPUS = 2,
    EXPERT_CACHE_PATH_MAX = 4096
};

static const char EXPERT_CACHE_MAGIC[8] = {'A', 'S', 'M', 'E', 'X', 'P', 'C', '1'};

struct expert_cache_header {
    char magic[8];
    uint32_t version;
    uint32_t nlayers;
    uint32_t nexp;
    uint32_t gpu_count;
    uint64_t model_size;
    uint32_t heat_count;
    uint32_t age_count;
    uint32_t freq_count;
    uint32_t freq_accesses[EXPERT_CACHE_MAX_GPUS];
};

extern uint32_t *g_ram_heat;
extern uint32_t *g_ram_heat_age;
extern uint8_t g_ram_ready;
extern uint8_t *g_freq_table;
extern uint64_t g_expert_cache_total;
extern uint32_t g_cfg_nlayers;
extern uint32_t g_cfg_nexp;
extern uint64_t g_model_size;
extern uint8_t g_dual_gpu __attribute__((weak));

static char g_store_path[EXPERT_CACHE_PATH_MAX];
static int g_bound;
static int g_armed;
static int g_heat_restored;
static unsigned g_freq_cursor;
static uint8_t *g_live_freq[EXPERT_CACHE_MAX_GPUS];
static struct expert_cache_header g_snapshot_header;
static uint32_t *g_snapshot_heat;
static uint32_t *g_snapshot_age;
static uint8_t *g_snapshot_freq[EXPERT_CACHE_MAX_GPUS];
static int g_snapshot_ready;

static uint32_t expert_count(void)
{
    if (g_cfg_nlayers == 0 || g_cfg_nexp == 0)
        return 0;
    if (g_cfg_nexp > 0 && g_cfg_nlayers > UINT32_MAX / g_cfg_nexp)
        return 0;
    return g_cfg_nlayers * g_cfg_nexp;
}

static unsigned gpu_count(void)
{
    if (&g_dual_gpu && g_dual_gpu)
        return 2u;
    return 1u;
}

static int path_from_model(const char *model_path, char *out, size_t out_size)
{
    const char *override = getenv("ASM_EXPERT_CACHE_PATH");
    int written;

    if (override && override[0])
        written = snprintf(out, out_size, "%s", override);
    else if (model_path && model_path[0])
        written = snprintf(out, out_size, "%s.expertCache", model_path);
    else
        return 0;
    return written > 0 && (size_t)written < out_size;
}

static void clear_snapshot(void)
{
    unsigned gpu;

    free(g_snapshot_heat);
    free(g_snapshot_age);
    g_snapshot_heat = NULL;
    g_snapshot_age = NULL;
    for (gpu = 0; gpu < EXPERT_CACHE_MAX_GPUS; ++gpu) {
        free(g_snapshot_freq[gpu]);
        g_snapshot_freq[gpu] = NULL;
    }
    memset(&g_snapshot_header, 0, sizeof(g_snapshot_header));
    g_snapshot_ready = 0;
}

static int header_matches_live(const struct expert_cache_header *header)
{
    uint32_t keys = expert_count();

    if (memcmp(header->magic, EXPERT_CACHE_MAGIC, sizeof(header->magic)) != 0)
        return 0;
    if (header->version != EXPERT_CACHE_VERSION)
        return 0;
    if (header->nlayers != g_cfg_nlayers || header->nexp != g_cfg_nexp)
        return 0;
    if (header->model_size != g_model_size)
        return 0;
    if (header->heat_count != keys || header->age_count != g_cfg_nlayers)
        return 0;
    if (header->freq_count != keys)
        return 0;
    if (header->gpu_count == 0 || header->gpu_count > EXPERT_CACHE_MAX_GPUS)
        return 0;
    return 1;
}

static int read_exact(int fd, void *buffer, size_t bytes)
{
    uint8_t *cursor = buffer;

    while (bytes > 0) {
        ssize_t got = read(fd, cursor, bytes);
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0)
            return 0;
        cursor += (size_t)got;
        bytes -= (size_t)got;
    }
    return 1;
}

static int write_exact(int fd, const void *buffer, size_t bytes)
{
    const uint8_t *cursor = buffer;

    while (bytes > 0) {
        ssize_t put = write(fd, cursor, bytes);
        if (put < 0 && errno == EINTR)
            continue;
        if (put <= 0)
            return 0;
        cursor += (size_t)put;
        bytes -= (size_t)put;
    }
    return 1;
}

static int load_snapshot(void)
{
    struct expert_cache_header header;
    unsigned gpu;
    int fd;

    if (g_snapshot_ready)
        return 1;
    if (!g_bound)
        return 0;
    fd = open(g_store_path, O_RDONLY);
    if (fd < 0)
        return 0;
    if (!read_exact(fd, &header, sizeof(header)) || !header_matches_live(&header)) {
        close(fd);
        return 0;
    }
    g_snapshot_heat = calloc(header.heat_count, sizeof(uint32_t));
    g_snapshot_age = calloc(header.age_count, sizeof(uint32_t));
    if (!g_snapshot_heat || !g_snapshot_age)
        goto fail;
    if (!read_exact(fd, g_snapshot_heat, header.heat_count * sizeof(uint32_t)))
        goto fail;
    if (!read_exact(fd, g_snapshot_age, header.age_count * sizeof(uint32_t)))
        goto fail;
    for (gpu = 0; gpu < header.gpu_count; ++gpu) {
        g_snapshot_freq[gpu] = calloc(header.freq_count, 1);
        if (!g_snapshot_freq[gpu])
            goto fail;
        if (!read_exact(fd, g_snapshot_freq[gpu], header.freq_count))
            goto fail;
    }
    close(fd);
    g_snapshot_header = header;
    g_snapshot_ready = 1;
    return 1;
fail:
    close(fd);
    clear_snapshot();
    return 0;
}

static void restore_heat(void)
{
    if (g_heat_restored || !g_ram_ready || !g_ram_heat || !g_ram_heat_age)
        return;
    if (!g_snapshot_ready)
        return;
    memcpy(g_ram_heat, g_snapshot_heat, g_snapshot_header.heat_count * sizeof(uint32_t));
    memcpy(g_ram_heat_age, g_snapshot_age, g_snapshot_header.age_count * sizeof(uint32_t));
    g_heat_restored = 1;
}

static void remember_live_freq(unsigned gpu)
{
    if (gpu >= EXPERT_CACHE_MAX_GPUS)
        return;
    g_live_freq[gpu] = g_freq_table;
}

static void restore_freq(void)
{
    unsigned gpu = g_freq_cursor;

    if (!g_freq_table || g_expert_cache_total == 0)
        return;
    if (gpu >= gpu_count())
        return;
    remember_live_freq(gpu);
    g_freq_cursor++;
    if (!g_snapshot_ready || gpu >= g_snapshot_header.gpu_count)
        return;
    if (g_snapshot_header.freq_count != g_expert_cache_total)
        return;
    memcpy(g_freq_table, g_snapshot_freq[gpu], g_snapshot_header.freq_count);
}

static const uint8_t *freq_bytes_for_gpu(unsigned gpu)
{
    if (gpu < EXPERT_CACHE_MAX_GPUS && g_live_freq[gpu])
        return g_live_freq[gpu];
    if (gpu == 0)
        return g_freq_table;
    return NULL;
}

static void fill_header(struct expert_cache_header *header)
{
    uint32_t keys = expert_count();

    memset(header, 0, sizeof(*header));
    memcpy(header->magic, EXPERT_CACHE_MAGIC, sizeof(header->magic));
    header->version = EXPERT_CACHE_VERSION;
    header->nlayers = g_cfg_nlayers;
    header->nexp = g_cfg_nexp;
    header->gpu_count = gpu_count();
    header->model_size = g_model_size;
    header->heat_count = keys;
    header->age_count = g_cfg_nlayers;
    header->freq_count = keys;
}

static int write_freq_table(int fd, unsigned gpu, uint32_t freq_count)
{
    const uint8_t *freq = freq_bytes_for_gpu(gpu);
    uint8_t *zeros;

    if (freq)
        return write_exact(fd, freq, freq_count);
    zeros = calloc(freq_count, 1);
    if (!zeros)
        return 0;
    if (!write_exact(fd, zeros, freq_count)) {
        free(zeros);
        return 0;
    }
    free(zeros);
    return 1;
}

static int write_snapshot_file(const char *path, const struct expert_cache_header *header)
{
    unsigned gpu;
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);

    if (fd < 0)
        return 0;
    if (!write_exact(fd, header, sizeof(*header)))
        goto fail;
    if (g_ram_heat && !write_exact(fd, g_ram_heat, header->heat_count * sizeof(uint32_t)))
        goto fail;
    if (g_ram_heat_age && !write_exact(fd, g_ram_heat_age, header->age_count * sizeof(uint32_t)))
        goto fail;
    for (gpu = 0; gpu < header->gpu_count; ++gpu) {
        if (!write_freq_table(fd, gpu, header->freq_count))
            goto fail;
    }
    if (fsync(fd) != 0)
        goto fail;
    close(fd);
    return 1;
fail:
    close(fd);
    unlink(path);
    return 0;
}

static void save_on_signal(int signo)
{
    expertCache_save();
    signal(signo, SIG_DFL);
    raise(signo);
}

void expertCache_bind(const char *model_path)
{
    g_bound = path_from_model(model_path, g_store_path, sizeof(g_store_path));
    g_heat_restored = 0;
    g_freq_cursor = 0;
    expertCache_drop_live();
    clear_snapshot();
}

void expertCache_restore_current(void)
{
    if (!g_bound)
        return;
    load_snapshot();
    restore_heat();
    restore_freq();
}

void expertCache_save(void)
{
    struct expert_cache_header header;
    char tmp_path[EXPERT_CACHE_PATH_MAX];
    int written;

    if (!g_bound || !g_ram_ready || !g_ram_heat || !g_ram_heat_age)
        return;
    if (expert_count() == 0)
        return;
    fill_header(&header);
    written = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", g_store_path);
    if (written <= 0 || (size_t)written >= sizeof(tmp_path))
        return;
    if (!write_snapshot_file(tmp_path, &header))
        return;
    if (rename(tmp_path, g_store_path) != 0)
        unlink(tmp_path);
}

void expertCache_drop_live(void)
{
    unsigned gpu;

    for (gpu = 0; gpu < EXPERT_CACHE_MAX_GPUS; ++gpu)
        g_live_freq[gpu] = NULL;
    g_freq_cursor = 0;
}

void expertCache_forget_gpu(unsigned gpu)
{
    if (gpu >= EXPERT_CACHE_MAX_GPUS)
        return;
    g_live_freq[gpu] = NULL;
}

void expertCache_prepare_restore_gpu(unsigned gpu)
{
    if (gpu >= EXPERT_CACHE_MAX_GPUS)
        return;
    g_live_freq[gpu] = NULL;
    g_freq_cursor = gpu;
}

void expertCache_arm(void)
{
    if (g_armed)
        return;
    signal(SIGTERM, save_on_signal);
    signal(SIGINT, save_on_signal);
    g_armed = 1;
}
