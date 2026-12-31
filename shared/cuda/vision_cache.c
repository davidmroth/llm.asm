/* Free GPU 1's expert cache only while a separate vision encoder runs. */
#define _POSIX_C_SOURCE 200809L
#include "vision_cache.h"

#include <stdint.h>

enum { EXPERT_HOST_CACHED = 1 };

extern void cuda_sync(void);
extern void expert_cache_release(void);
extern void expert_cache_init(void *model);
extern void expertCache_save(void);
extern void expertCache_forget_gpu(unsigned gpu);
extern void expertCache_prepare_restore_gpu(unsigned gpu);
extern void switch_device(void *runtime);
extern unsigned char peer_rt[];
extern unsigned char g_engine_rt[];
extern uint8_t g_dual_gpu;
extern uint8_t g_vision_dynamic;
extern uint32_t g_expert_cache_mode;
extern uint64_t g_local_slots;
extern uint64_t g_expert_cache_slots;
extern uint64_t g_expert_cache_bytes;
extern uint64_t g_exp_bundle_bytes;

static int parked;
static void *bound_model;

void vision_cache_bind(void *model)
{
    bound_model = model;
}

int vision_cache_is_parked(void)
{
    return parked;
}

static int park_current_gpu1_cache(void)
{
    uint64_t parked_slots;
    uint64_t parked_bytes;

    if (g_expert_cache_mode != EXPERT_HOST_CACHED)
        return 0;
    cuda_sync();
    expertCache_save();
    parked_slots = g_local_slots;
    parked_bytes = parked_slots * g_exp_bundle_bytes;
    expertCache_forget_gpu(1);
    expert_cache_release();
    if (g_expert_cache_slots >= parked_slots)
        g_expert_cache_slots -= parked_slots;
    if (g_expert_cache_bytes >= parked_bytes)
        g_expert_cache_bytes -= parked_bytes;
    parked = 1;
    return 1;
}

int vision_cache_park_gpu1(void)
{
    int parked_ok;

    if (parked)
        return 1;
    if (!g_vision_dynamic || !g_dual_gpu)
        return 0;
    switch_device(peer_rt);
    parked_ok = park_current_gpu1_cache();
    switch_device(g_engine_rt);
    return parked_ok;
}

int vision_cache_restore_gpu1(void)
{
    if (!parked)
        return 1;
    if (!bound_model || !g_dual_gpu)
        return 0;
    switch_device(peer_rt);
    expertCache_prepare_restore_gpu(1);
    expert_cache_init(bound_model);
    parked = 0;
    switch_device(g_engine_rt);
    return 1;
}
