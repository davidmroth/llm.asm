#ifndef PROMPT_DRAFT_H
#define PROMPT_DRAFT_H

#include <stddef.h>
#include <stdint.h>

enum { DRAFT_LIMIT = 8 };

struct draft_score {
    size_t rounds, proposed, accepted, verified;
};

/* Only the committed prefix may be passed to the predictor. */
size_t prompt_draft(const uint32_t *history, size_t known, uint32_t guesses[DRAFT_LIMIT]);
struct draft_score score_draft(const uint32_t *prompt, size_t prompt_size,
                               const uint32_t *outputs, size_t output_size);
void report_draft(const uint32_t *prompt, size_t prompt_size,
                  const uint32_t *outputs, size_t output_size);

#endif
