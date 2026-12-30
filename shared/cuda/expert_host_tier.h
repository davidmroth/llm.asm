#ifndef EXPERT_HOST_TIER_H
#define EXPERT_HOST_TIER_H

#include <stdint.h>

/* Bounded pinned host cache of routed expert bundles.
 * Hits DMA from the pinned slot and skip the staging bounce copy. */

void expert_host_tier_init(void);
void expert_host_tier_reset(void);
void expert_host_tier_begin_prefill(void);
void expert_host_tier_note_decode(void);
void expert_host_tier_retire(void);

/* Returns a pinned bundle pointer, or NULL to use the staging path. */
void *expert_host_tier_bind(const void *mmap_bundle);

int expert_host_tier_enabled(void);
uint64_t expert_host_tier_hits(void);
uint64_t expert_host_tier_misses(void);
uint64_t expert_host_tier_fallbacks(void);

#endif
