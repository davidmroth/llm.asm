/* Background decode disk-read preparation for host-cached experts.
 *
 * The writing thread used to rank guessed experts, probe pages with mincore,
 * and start readahead on every decode layer, then again for the next layers.
 * This worker does that work once per layer, remembers recently confirmed
 * residents, and leaves the writing thread free. Prefetch is advisory: GPU
 * uploads still use the exact routed IDs, so output cannot change.
 */
#ifndef ASM_CUDA_RAM_DECODE_PREP_H
#define ASM_CUDA_RAM_DECODE_PREP_H

#include <stdint.h>

enum {
    RAM_RESIDENT_TTL_TOKENS = 16,
    RAM_PREP_MAX_LAYERS = 128
};

void ram_state_lock(void);
void ram_state_unlock(void);

void ram_resident_remember(const void *bundle);
int ram_resident_known(const void *bundle);
void ram_resident_forget(const void *bundle);
void ram_resident_forget_all(void);

/* Drain leftover decode prep, bump the token generation, clear per-layer flags. */
void ram_decode_prep_begin(void);

/* Drain decode prep and drop the resident cache before a prefill. */
void ram_decode_prep_begin_prefill(void);

/* Queue this layer and the lookahead window. Never waits for mincore. */
void ram_decode_prep_submit(uint32_t layer);

/* Wait until this layer's queued prep finished. No-op if it was never queued. */
void ram_decode_prep_wait(uint32_t layer);

void ram_decode_prep_drain(void);
void ram_decode_prep_shutdown(void);

#endif /* ASM_CUDA_RAM_DECODE_PREP_H */
