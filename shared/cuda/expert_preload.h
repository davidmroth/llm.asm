#ifndef EXPERT_PRELOAD_H
#define EXPERT_PRELOAD_H

/* After usage tables restore, seat each owned layer's hottest experts in VRAM.
 * A cache with no recorded usage stays empty. */
void expert_cache_preload_hot(void);

#endif
