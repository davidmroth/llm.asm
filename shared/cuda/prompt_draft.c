#define _POSIX_C_SOURCE 200809L
#include "prompt_draft.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { HISTORY_LIMIT = 4096, MIN_SUFFIX = 2, MAX_SUFFIX = 8 };

size_t prompt_draft(const uint32_t *history, size_t known, uint32_t guesses[DRAFT_LIMIT])
{
    size_t start = known > HISTORY_LIMIT ? known - HISTORY_LIMIT : 0;
    size_t best = MIN_SUFFIX - 1, next = known;
    /* Newest occurrence wins ties. Never extrapolate past the committed prefix. */
    for (size_t end = known; end > start + best + 1; ) {
        --end;
        size_t matched = 0;
        while (matched < MAX_SUFFIX && matched < end - start &&
               history[end - matched - 1] == history[known - matched - 1])
            ++matched;
        if (matched > best) {
            best = matched;
            next = end;
            if (best == MAX_SUFFIX)
                break;
        }
    }
    size_t count = known - next;
    if (count > DRAFT_LIMIT)
        count = DRAFT_LIMIT;
    if (count)
        memcpy(guesses, history + next, count * sizeof(*guesses));
    return count;
}

struct draft_score score_draft(const uint32_t *prompt, size_t prompt_size,
                               const uint32_t *outputs, size_t output_size)
{
    struct draft_score score = {0};
    if (output_size < 2)
        return score;
    uint32_t history[HISTORY_LIMIT + DRAFT_LIMIT + 1], guesses[DRAFT_LIMIT];
    size_t kept = prompt_size < HISTORY_LIMIT ? prompt_size : HISTORY_LIMIT;
    if (kept)
        memcpy(history, prompt + (prompt_size - kept), kept * sizeof(*history));
    history[kept++] = outputs[0]; /* First output is already known from prefill. */
    for (size_t pos = 1; pos < output_size; ) {
        if (kept > HISTORY_LIMIT) {
            memmove(history, history + (kept - HISTORY_LIMIT), HISTORY_LIMIT * sizeof(*history));
            kept = HISTORY_LIMIT;
        }
        size_t proposed = prompt_draft(history, kept, guesses);
        if (proposed >= output_size - pos)
            proposed = output_size - pos - 1;
        size_t accepted = 0;
        while (accepted < proposed && guesses[accepted] == outputs[pos + accepted])
            ++accepted;
        ++score.rounds;
        score.proposed += proposed;
        score.verified += proposed + 1;
        score.accepted += accepted;
        /* Commit only the accepted prefix and the target's correction or bonus. */
        memcpy(history + kept, outputs + pos, (accepted + 1) * sizeof(*history));
        kept += accepted + 1;
        pos += accepted + 1;
    }
    return score;
}

void report_draft(const uint32_t *prompt, size_t prompt_size,
                  const uint32_t *outputs, size_t output_size)
{
    struct timespec start, end;
    if (clock_gettime(CLOCK_MONOTONIC, &start))
        abort();
    struct draft_score score = score_draft(prompt, prompt_size, outputs, output_size);
    if (clock_gettime(CLOCK_MONOTONIC, &end))
        abort();
    double us = (end.tv_sec - start.tv_sec) * 1e6 + (end.tv_nsec - start.tv_nsec) / 1e3;
    fprintf(stderr, "\nPrompt draft: rounds=%zu proposed=%zu accepted=%zu verified=%zu "
            "tokens/round=%.3f replay_us=%.2f\n", score.rounds, score.proposed,
            score.accepted, score.verified,
            score.rounds ? 1.0 + (double)score.accepted / score.rounds : 0.0, us);
}
