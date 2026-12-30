#ifndef EXPERT_LOOKAHEAD_H
#define EXPERT_LOOKAHEAD_H

#include <stddef.h>
#include <stdint.h>

/* CLI benchmark ABI. No worker state or prediction policy.
 * Grouped and exact modes both keep serial Q4 decode kernels. */
enum replay_mode {
    SERIAL_CONTROL = 0, ADVANCE_UPLOAD = 1, RECORD_ROUTES = 2,
    SERIAL_REFERENCE = 3, RECORD_GROUPS = 4, GROUP_CONTROL = 5, GROUP_ADVANCE = 6,
    RECORD_EXACT = 7, EXACT_CONTROL = 8, EXACT_ADVANCE = 9
};
enum { EXPERT_PLANES = 4, GROUP_WIDTH = 9 };

/* moe_bucket_tokens emits one sorted tile per expert for <= 9 rows. */
struct expert_tile { uint32_t expert, start, end, reserved; };

unsigned lookahead_begin(unsigned mode, unsigned inputs);
void lookahead_finish(void);
void lookahead_check_predictions(const uint32_t *predictions, unsigned inputs);
int lookahead_route(unsigned layer, const uint32_t *ids, uint32_t *slots);
int lookahead_group_route(unsigned layer, unsigned rows, const struct expert_tile *tiles,
                          unsigned count);
void lookahead_dispatch(void *ring, unsigned capacity, const uintptr_t *planes,
                        const size_t *strides);
void lookahead_defer(unsigned slot, const void *bundle);
extern uint64_t lookahead_staged;
extern uint32_t lookahead_exact;

#endif
