#include <assert.h>
#include <stdint.h>
#include <stdio.h>

extern uint32_t pair_all_ids[];
extern float pair_all_w[];
extern uint32_t pair_ids0[];
extern float pair_w0[];
extern uint32_t pair_n0;
extern uint32_t pair_ids1[];
extern float pair_w1[];
extern uint32_t pair_n1;
void decode_pair_split_routes(uint32_t count);

static void test_even_and_odd_experts_split_across_cards(void) {
    pair_all_ids[0] = 4;
    pair_all_ids[1] = 7;
    pair_all_ids[2] = 2;
    pair_all_ids[3] = 9;
    pair_all_w[0] = 0.4f;
    pair_all_w[1] = 0.3f;
    pair_all_w[2] = 0.2f;
    pair_all_w[3] = 0.1f;
    decode_pair_split_routes(4);
    assert(pair_n0 == 2);
    assert(pair_n1 == 2);
    assert(pair_ids0[0] == 4);
    assert(pair_ids0[1] == 2);
    assert(pair_ids1[0] == 7);
    assert(pair_ids1[1] == 9);
    assert(pair_w0[0] == 0.4f);
    assert(pair_w1[1] == 0.1f);
    printf("split even/odd routes: gpu0 %u gpu1 %u\n", pair_n0, pair_n1);
}

static void test_one_card_can_receive_every_expert(void) {
    pair_all_ids[0] = 1;
    pair_all_ids[1] = 3;
    pair_all_w[0] = 0.6f;
    pair_all_w[1] = 0.4f;
    decode_pair_split_routes(2);
    assert(pair_n0 == 0);
    assert(pair_n1 == 2);
    printf("all-odd routes stay on gpu1\n");
}

int main(void) {
    test_even_and_odd_experts_split_across_cards();
    test_one_card_can_receive_every_expert();
    return 0;
}
