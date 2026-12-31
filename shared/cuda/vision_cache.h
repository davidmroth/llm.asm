#ifndef VISION_CACHE_H
#define VISION_CACHE_H

/* GPU 1 keeps its full expert cache until an image encode needs the card.
 * Park frees that cache back to the CUDA driver. Restore rebuilds it. */

void vision_cache_bind(void *model);
int vision_cache_park_gpu1(void);
int vision_cache_restore_gpu1(void);
int vision_cache_is_parked(void);

#endif
