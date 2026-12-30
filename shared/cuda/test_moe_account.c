/* Run the real worker accounting with a deterministic clock and CUDA boundary. */
#include <assert.h>
#include <stdint.h>
#include <string.h>

enum { KEYS = 48 * 512, READ = 0, WRITE = 160, UPLOAD = 16, MATH = 24 };
typedef struct {
    uint64_t drive, stage, upload, math, peer;
    uint64_t picks, cached, uploads, bytes, faults;
} Card;
extern struct { Card cards[4]; uint32_t heat[KEYS]; } moe_reply;
extern uint32_t moe_evictions[KEYS];
extern uint64_t moe_evict_total;
extern uint8_t moe_enabled, moe_invalid;
extern void moe_reset(void), moe_begin(unsigned), moe_end(void), moe_switch(void);
extern void moe_record_eviction(unsigned);
extern void moe_gpu_start(void *, unsigned), moe_gpu_end(void *), moe_collect(void);
extern void moe_prefill_routes(unsigned, const void *);
extern void moe_decode_routes(unsigned, const uint32_t *, unsigned);
extern void moe_stage_begin(void), moe_stage_end(uint64_t), moe_stage_helper_faults(uint64_t);

uint8_t g_dual_gpu = 1;
uint32_t pf_installed;
static int32_t slots[KEYS];
int32_t *g_exp_key_to_slot = slots;
static uint64_t now;
static unsigned allocated;
static uint32_t events[16];
static int fail_timing;
uint64_t sys_clock_ns(void) { return now; }

int cuEventCreate(uint32_t **event, unsigned flags) {
    assert(!flags && allocated < 16);
    *event = &events[allocated++];
    return 0;
}
int cuEventRecord(uint32_t *event, void *stream) {
    assert(stream == &slots[pf_installed]);
    *event = now;
    return 0;
}
int cuEventElapsedTime(float *ms, uint32_t *start, uint32_t *end) {
    *ms = (float)(*end - *start) / 1000000;
    return fail_timing;
}
static void measure(unsigned field, uint64_t ns) {
    moe_gpu_start(&slots[pf_installed], field);
    now += ns;
    moe_gpu_end(&slots[pf_installed]);
}
static void test_pass_accounts_for_each_card(void) {
    moe_reset();
    moe_begin(READ);
    measure(UPLOAD, 2000000);
    measure(MATH, 1000000);
    moe_switch();
    pf_installed = 1;
    measure(MATH, 4000000);
    moe_switch();
    pf_installed = 0;
    moe_end();
    const Card *read = moe_reply.cards;
    assert(read[0].upload == 2000000 && read[0].math == 1000000);
    assert(read[0].peer == 4000000 && read[1].peer == 3000000);
    assert(read[1].math == 4000000 && read[1].upload == 0);
    assert(read[0].upload + read[0].math + read[0].peer == 7000000);
    assert(read[1].math + read[1].peer == 7000000);
    unsigned initial = allocated;
    now += 9000000; /* gap between grants */
    moe_begin(WRITE);
    measure(MATH, 500000);
    moe_collect();
    moe_end();
    assert(moe_reply.cards[2].math == 500000 && moe_reply.cards[3].peer == 500000);
    assert(allocated == initial && !moe_invalid);
}
static void test_routes_are_layer_specific_and_tiles_are_counted_once(void) {
    moe_reset();
    memset(slots, -1, sizeof slots);
    slots[7] = 0;
    const uint32_t tasks[][4] = {{3}, {7,0,35}, {7,32,35}, {8,35,38}};
    moe_begin(READ);
    moe_prefill_routes(0, tasks);
    assert(moe_reply.cards[0].picks == 38 && moe_reply.cards[0].cached == 35);
    const uint32_t ids[] = {7,8};
    moe_begin(WRITE);
    pf_installed = 1;
    moe_decode_routes(47, ids, 2);
    assert(moe_reply.cards[3].picks == 2 && !moe_reply.cards[3].cached);
    assert(moe_reply.heat[7] == 35 && moe_reply.heat[8] == 3);
    assert(moe_reply.heat[47*512 + 7] == 1);
    pf_installed = 0;
    moe_reset();
    assert(!moe_reply.heat[7] && !moe_reply.cards[3].picks);
}
static void test_transfer_counters_are_not_gpu_time(void) {
    moe_begin(WRITE);
    moe_stage_begin();
    now += 1000000;
    moe_stage_end(4096);
    Card card = moe_reply.cards[2];
    assert(card.bytes == 4096 && card.uploads == 1 && !card.upload);
    assert(card.stage + card.drive <= 1000000);
}
static void test_stage_spans_are_isolated_per_device(void) {
    moe_reset();
    moe_begin(WRITE);
    pf_installed = 0;
    moe_stage_begin();
    now += 1000000;
    pf_installed = 1;
    moe_stage_begin();
    now += 250000;
    moe_stage_end(2048);
    pf_installed = 0;
    moe_stage_end(4096);
    assert(moe_reply.cards[2].bytes == 4096 && moe_reply.cards[2].uploads == 1);
    assert(moe_reply.cards[3].bytes == 2048 && moe_reply.cards[3].uploads == 1);
    assert(moe_reply.cards[2].stage + moe_reply.cards[2].drive <= 1250000);
    assert(moe_reply.cards[3].stage + moe_reply.cards[3].drive <= 250000);
}
static void test_helper_faults_count_as_drive_wait_for_one_span(void) {
    moe_reset();
    moe_begin(WRITE);
    pf_installed = 0;
    moe_stage_begin();
    now += 1000000;
    moe_stage_helper_faults(5);
    moe_stage_end(4096);
    assert(moe_reply.cards[2].faults == 5 && moe_reply.cards[2].drive > 0);
    moe_stage_begin();
    moe_stage_end(4096);
    assert(moe_reply.cards[2].faults == 5);
}
static void test_collect_keeps_an_open_gpu_sample(void) {
    moe_reset();
    moe_begin(WRITE);
    measure(UPLOAD, 2000000);
    moe_gpu_start(&slots[pf_installed], MATH);
    now += 1000000;
    moe_collect();
    moe_gpu_end(&slots[pf_installed]);
    moe_collect();
    moe_end();
    assert(moe_reply.cards[2].upload == 2000000);
    assert(moe_reply.cards[2].math == 1000000);
    assert(!moe_invalid);
}
static void test_failed_sample_is_discarded(void) {
    moe_reset();
    fail_timing = 1;
    measure(MATH, 500000);
    moe_collect();
    assert(moe_invalid && !moe_reply.cards[2].math);
    moe_reset();
    assert(!moe_invalid);
}
static void test_eviction_churn_tracks_keys_and_resets(void) {
    moe_reset();
    moe_enabled = 0;
    moe_record_eviction(7);
    assert(moe_evict_total == 0 && moe_evictions[7] == 0);
    moe_enabled = 1;
    moe_record_eviction(7);
    moe_record_eviction(7);
    moe_record_eviction(47 * 512 + 3);
    moe_record_eviction(KEYS); /* out of bounds ignored */
    assert(moe_evict_total == 3);
    assert(moe_evictions[7] == 2);
    assert(moe_evictions[47 * 512 + 3] == 1);
    moe_reset();
    assert(moe_evict_total == 0 && moe_evictions[7] == 0);
}
int main(void) {
    measure(MATH, 1);
    assert(!allocated);
    moe_enabled = 1;
    test_pass_accounts_for_each_card();
    test_routes_are_layer_specific_and_tiles_are_counted_once();
    test_transfer_counters_are_not_gpu_time();
    test_stage_spans_are_isolated_per_device();
    test_helper_faults_count_as_drive_wait_for_one_span();
    test_collect_keeps_an_open_gpu_sample();
    test_failed_sample_is_discarded();
    test_eviction_churn_tracks_keys_and_resets();
}
