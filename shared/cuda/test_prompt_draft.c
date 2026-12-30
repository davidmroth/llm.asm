#include "prompt_draft.h"
#include <assert.h>
#include <stdio.h>

static void test_never_reads_uncommitted_tokens(void)
{
    uint32_t history[] = {1, 2, 1, 2, 99, 100}, guesses[DRAFT_LIMIT];
    assert(prompt_draft(history, 3, guesses) == 0);
    assert(prompt_draft(history, 4, guesses) == 2);
    assert(guesses[0] == 1 && guesses[1] == 2);
}

static void test_prefers_longest_then_latest(void)
{
    uint32_t history[] = {1,2,3,4,1,2,3,5,2,3,6,1,2,3}, guesses[DRAFT_LIMIT];
    assert(prompt_draft(history, 14, guesses) == 7);
    assert(guesses[0] == 5);
}

static void test_stops_at_first_rejection(void)
{
    uint32_t prompt[] = {1,2,3,4,5,1}, output[] = {2,3,9,5,6};
    struct draft_score score = score_draft(prompt, 6, output, 5);
    assert(score.rounds == 3 && score.accepted == 1);
    assert(score.proposed == 3 && score.verified == 6);
}

static void test_commits_bonus_after_full_match(void)
{
    uint32_t prompt[] = {1,2,3,4,5,1}, output[] = {2,3,4,5,6};
    struct draft_score score = score_draft(prompt, 6, output, 5);
    assert(score.rounds == 1 && score.accepted == 3 && score.verified == 4);
}

static void test_counts_no_match_rounds(void)
{
    uint32_t output[] = {1,2,3,4};
    assert(score_draft(NULL, 0, output, 1).rounds == 0);
    struct draft_score score = score_draft(NULL, 0, output, 4);
    assert(score.rounds == 3 && !score.proposed && !score.accepted);
}

static void test_caps_guesses_and_evicts_old_history(void)
{
    uint32_t prompt[4200] = {1,2,3}, guesses[DRAFT_LIMIT];
    prompt[4198] = 1;
    prompt[4199] = 2;
    assert(prompt_draft(prompt, 4200, guesses) == 0);
    uint32_t output[100] = {0};
    struct draft_score score = score_draft(prompt, 4198, output, 100);
    assert(score.accepted + score.rounds == 99);
    assert(score.proposed <= score.rounds * DRAFT_LIMIT);
}

int main(void)
{
    test_never_reads_uncommitted_tokens();
    test_prefers_longest_then_latest();
    test_stops_at_first_rejection();
    test_commits_bonus_after_full_match();
    test_counts_no_match_rounds();
    test_caps_guesses_and_evicts_old_history();
    puts("Prompt draft: causal history, rejection, bonus, misses and bounds OK");
}
