/* Seat historically hot experts in the GPU cache after usage tables restore.
 * Ranking stays per layer so decode can hit every layer it walks. */
#define _POSIX_C_SOURCE 200809L
#include "expert_preload.h"

#include <stdint.h>
#include <stdio.h>

enum {
    EXPERT_HOST_CACHED = 1,
    LAYER_DESC_BYTES = 288,
    LAYER_GATE_UP_WQ = 208,
    MAX_EXPERTS = 1024
};

extern int32_t expert_cache_install_hot(const void *host_bundle, uint32_t layer,
                                        uint32_t expert, uint32_t stage);
extern void cuda_stream_sync(void *stream);

extern uint32_t g_expert_cache_mode;
extern uint32_t g_cfg_nlayers;
extern uint32_t g_cfg_nexp;
extern uint32_t g_cfg_topk;
extern uint64_t g_local_slots;
extern uint64_t g_exp_bundle_bytes;
extern uint8_t *g_exp_host_base;
extern uint32_t *g_exp_key_to_slot;
extern uint8_t *g_freq_table;
extern uint32_t *g_ram_heat;
extern uint8_t g_ram_ready;
extern uint8_t *g_layer_descs;
extern void *g_stream;
extern uint32_t g_exp_local_layers;
extern uint32_t g_exp_swap_base;
extern uint32_t g_exp_swap_n;
extern uint8_t g_dual_gpu;
extern uint32_t pf_installed;

static uint32_t managed_slots(void)
{
    if (g_exp_swap_n != 0 && g_exp_swap_base != 0)
        return g_exp_swap_base;
    if (g_local_slots > UINT32_MAX)
        return UINT32_MAX;
    return (uint32_t)g_local_slots;
}

static uint32_t owned_layer_count(void)
{
    if (g_exp_local_layers != 0)
        return g_exp_local_layers;
    if (g_dual_gpu && g_cfg_nlayers >= 2)
        return g_cfg_nlayers / 2;
    return g_cfg_nlayers;
}

static uint32_t first_owned_layer(void)
{
    if (!g_dual_gpu || g_cfg_nlayers < 2)
        return 0;
    if (g_exp_local_layers == g_cfg_nlayers)
        return 0;
    return pf_installed ? g_cfg_nlayers / 2 : 0;
}

static uint32_t layer_quota(uint32_t owned_layers)
{
    uint32_t slots = managed_slots();
    uint32_t quota;

    if (owned_layers == 0)
        return 0;
    quota = slots / owned_layers;
    if (quota < g_cfg_topk)
        quota = g_cfg_topk;
    if (quota > g_cfg_nexp)
        quota = g_cfg_nexp;
    return quota;
}

static int usage_recorded(void)
{
    uint32_t key;
    uint32_t keys = g_cfg_nlayers * g_cfg_nexp;

    if (g_ram_ready && g_ram_heat) {
        for (key = 0; key < keys; ++key) {
            if (g_ram_heat[key] != 0)
                return 1;
        }
    }
    if (g_freq_table) {
        for (key = 0; key < keys; ++key) {
            if (g_freq_table[key] != 0)
                return 1;
        }
    }
    return 0;
}

static uint32_t expert_heat(uint32_t key)
{
    if (!g_ram_ready || !g_ram_heat)
        return 0;
    return g_ram_heat[key];
}

static uint32_t expert_freq(uint32_t key)
{
    if (!g_freq_table)
        return 0;
    return g_freq_table[key];
}

static int hotter_expert(uint32_t layer, uint32_t left, uint32_t right)
{
    uint32_t left_key = layer * g_cfg_nexp + left;
    uint32_t right_key = layer * g_cfg_nexp + right;
    uint32_t left_heat = expert_heat(left_key);
    uint32_t right_heat = expert_heat(right_key);

    if (left_heat != right_heat)
        return left_heat > right_heat;
    if (expert_freq(left_key) != expert_freq(right_key))
        return expert_freq(left_key) > expert_freq(right_key);
    return left < right;
}

static int expert_has_usage(uint32_t layer, uint32_t expert)
{
    uint32_t key = layer * g_cfg_nexp + expert;

    return expert_heat(key) != 0 || expert_freq(key) != 0;
}

static uint32_t rank_layer_experts(uint32_t layer, uint32_t quota, uint32_t *order)
{
    uint32_t expert;
    uint32_t ranked = 0;

    for (expert = 0; expert < g_cfg_nexp; ++expert) {
        uint32_t place;

        if (!expert_has_usage(layer, expert))
            continue;
        place = ranked;
        while (place > 0 && hotter_expert(layer, expert, order[place - 1])) {
            order[place] = order[place - 1];
            --place;
        }
        order[place] = expert;
        ++ranked;
    }
    if (ranked > quota)
        ranked = quota;
    return ranked;
}

static const void *expert_bundle(uint32_t layer, uint32_t expert)
{
    const uint8_t *desc;
    uint64_t layer_off;

    if (!g_layer_descs || !g_exp_host_base || g_exp_bundle_bytes == 0)
        return NULL;
    desc = g_layer_descs + (uint64_t)layer * LAYER_DESC_BYTES;
    layer_off = *(const uint64_t *)(desc + LAYER_GATE_UP_WQ);
    return g_exp_host_base + layer_off + (uint64_t)expert * g_exp_bundle_bytes;
}

static uint32_t preload_layer(uint32_t layer, uint32_t quota, uint32_t stage)
{
    uint32_t order[MAX_EXPERTS];
    uint32_t ranked;
    uint32_t index;

    if (g_cfg_nexp > MAX_EXPERTS)
        return stage;
    ranked = rank_layer_experts(layer, quota, order);
    for (index = 0; index < ranked; ++index) {
        const void *bundle = expert_bundle(layer, order[index]);
        int32_t installed;

        if (!bundle)
            return stage;
        installed = expert_cache_install_hot(bundle, layer, order[index], stage);
        if (installed < 0)
            return stage;
        stage = (uint32_t)installed;
    }
    return stage;
}

void expert_cache_preload_hot(void)
{
    uint32_t owned_layers;
    uint32_t first_layer;
    uint32_t quota;
    uint32_t layer;
    uint32_t stage = 0;
    uint32_t loaded = 0;

    if (g_expert_cache_mode != EXPERT_HOST_CACHED)
        return;
    if (!g_exp_key_to_slot || managed_slots() == 0)
        return;
    if (!usage_recorded())
        return;

    owned_layers = owned_layer_count();
    first_layer = first_owned_layer();
    quota = layer_quota(owned_layers);
    if (quota == 0 || first_layer + owned_layers > g_cfg_nlayers)
        return;

    for (layer = 0; layer < owned_layers; ++layer)
        stage = preload_layer(first_layer + layer, quota, stage);
    if (g_stream)
        cuda_stream_sync(g_stream);

    for (layer = 0; layer < owned_layers; ++layer) {
        uint32_t expert;
        uint32_t base = (first_layer + layer) * g_cfg_nexp;

        for (expert = 0; expert < g_cfg_nexp; ++expert) {
            if ((int32_t)g_exp_key_to_slot[base + expert] >= 0)
                ++loaded;
        }
    }
    fprintf(stderr, "Expert preload: %u experts\n", loaded);
}
