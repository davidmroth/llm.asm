/* Locked host copies of experts that are not currently on either GPU.
 *
 * The mmap slab stays the source of truth. This tier never pins experts the
 * GPUs already hold, never keeps a second copy of a seated expert, and always
 * leaves 8 GiB of RAM unlocked. Hits DMA from the pinned slot and skip the
 * staging bounce copy. */
#ifndef EXPERT_LOCKED_RAM_H
#define EXPERT_LOCKED_RAM_H

#include <stdint.h>

void expert_locked_ram_init(void);
void expert_locked_ram_reset(void);

/* Returns a pinned bundle pointer, or NULL to use the staging path. */
void *expert_locked_ram_bind(const void *mmap_bundle);

/* GPU admitted this key: drop any locked copy so nothing is stored twice. */
void expert_locked_ram_note_gpu_admit(uint32_t key);

/* GPU evicted this key: keep the bundle in a locked slot when budget allows. */
void expert_locked_ram_note_gpu_evict(uint32_t key, const void *mmap_bundle);

int expert_locked_ram_enabled(void);
uint64_t expert_locked_ram_budget_bytes(void);
uint64_t expert_locked_ram_hits(void);
uint64_t expert_locked_ram_misses(void);
uint64_t expert_locked_ram_fallbacks(void);

#endif
