#ifndef EXPERT_CACHE_H
#define EXPERT_CACHE_H

#include <stdint.h>

/* Persist the expert usage tables across worker restarts.
 * Heat ranks RAM prefetch. Frequency ranks the GPU expert cache.
 * A missing, stale, or mismatched file leaves the live tables unchanged. */

void expertCache_bind(const char *model_path);
void expertCache_restore_current(void);
void expertCache_save(void);
void expertCache_drop_live(void);
void expertCache_forget_gpu(unsigned gpu);
void expertCache_prepare_restore_gpu(unsigned gpu);
void expertCache_arm(void);

#endif
