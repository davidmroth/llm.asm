/* Benchmark-only linker wrappers. The extra mincore calls change timings;
 * compare elapsed times using ordinary, uninstrumented workers. */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

extern int expert_ram_bundle_in_ram(const void *source);
extern void __real_prefill_yield_memcpy(void *dst, const void *src, uint64_t bytes);
extern void __real_moe_begin(unsigned phase);
extern void __real_moe_reset(void);

/* Grant boundaries are single-threaded. Both cards hold the pipeline bind
 * lock on entry to the staging copy; the real copy may then yield it. */
static struct {
    unsigned active;
    uint64_t uploads, resident;
} prefill;

void __wrap_moe_reset(void)
{
    prefill.active = 0;
    prefill.uploads = prefill.resident = 0;
    __real_moe_reset();
}

void __wrap_moe_begin(unsigned phase)
{
    if (phase == 0) { /* MOE_READ can span multiple grants. */
        prefill.active = 1;
    } else if (prefill.active) {
        dprintf(STDERR_FILENO, "{\"ram_hits\":%llu,\"staged_bundles\":%llu}\n",
                (unsigned long long)prefill.resident, (unsigned long long)prefill.uploads);
        prefill.active = 0;
    }
    __real_moe_begin(phase);
}

void __wrap_prefill_yield_memcpy(void *dst, const void *src, uint64_t bytes)
{
    if (prefill.active) {
        ++prefill.uploads;
        prefill.resident += expert_ram_bundle_in_ram(src);
    }
    __real_prefill_yield_memcpy(dst, src, bytes);
}
