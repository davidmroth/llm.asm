#include "kernel_profile.h"

#include <stdlib.h>
#include <string.h>

typedef struct ProfileSpan {
    void *begin;
    void *end;
    uint32_t row;
} ProfileSpan;

typedef struct ProfileCard {
    ProfileSpan spans[KERNEL_PROFILE_SPANS];
    uint32_t pending;
} ProfileCard;

typedef struct KernelProfile {
    KernelProfileEvents events;
    ProfileCard cards[KERNEL_PROFILE_CARDS];
    KernelProfileRow rows[KERNEL_PROFILE_ROWS];
    uint32_t row_count;
    uint32_t every;
    uint32_t seen;
    uint32_t sampled;
    ProfileSpan *open;
    void *open_stream;
    bool sampling;
    bool failed;
} KernelProfile;

static KernelProfile profile;

void kernel_profile_reset(const KernelProfileEvents *events, uint32_t every)
{
    profile.events = *events;
    profile.every = every;
    profile.row_count = profile.seen = profile.sampled = 0;
    profile.open = NULL;
    profile.sampling = profile.failed = false;
    for (int card = 0; card < KERNEL_PROFILE_CARDS; card++)
        profile.cards[card].pending = 0;
}

static void fail_profile(const char *reason)
{
    fprintf(stderr, "kernel profile: stopped (%s)\n", reason);
    profile.failed = true;
    profile.sampling = false;
    profile.open = NULL;
}

bool kernel_profile_begin_token(void)
{
    profile.sampling = profile.every && !profile.failed && profile.seen % profile.every == 0;
    profile.seen++;
    profile.sampled += profile.sampling;
    return profile.sampling;
}

static bool is_same_row(const KernelProfileRow *row, uint32_t card, const char *name,
                        uint32_t grid_x, uint32_t grid_y)
{
    return row->card == card && row->grid_x == grid_x && row->grid_y == grid_y &&
           (row->name == name || strcmp(row->name, name) == 0);
}

static uint32_t find_row(uint32_t card, const char *name, uint32_t grid_x, uint32_t grid_y)
{
    for (uint32_t i = 0; i < profile.row_count; i++)
        if (is_same_row(&profile.rows[i], card, name, grid_x, grid_y))
            return i;
    if (profile.row_count == KERNEL_PROFILE_ROWS)
        return KERNEL_PROFILE_ROWS;
    profile.rows[profile.row_count] = (KernelProfileRow){name, card, grid_x, grid_y, 0, 0.0};
    return profile.row_count++;
}

static bool record_event(void **event, void *stream)
{
    if (!*event && profile.events.create(event) != 0) {
        *event = NULL;
        return false;
    }
    return profile.events.record(*event, stream) == 0;
}

void kernel_profile_begin_launch(uint32_t card, const char *name, uint32_t grid_x, uint32_t grid_y,
                                 void *stream)
{
    if (!profile.sampling)
        return;
    if (card >= KERNEL_PROFILE_CARDS || profile.cards[card].pending == KERNEL_PROFILE_SPANS) {
        fail_profile("too many launches");
        return;
    }
    uint32_t row = find_row(card, name, grid_x, grid_y);
    ProfileSpan *span = &profile.cards[card].spans[profile.cards[card].pending];
    if (row == KERNEL_PROFILE_ROWS || !record_event(&span->begin, stream)) {
        fail_profile("cannot start span");
        return;
    }
    span->row = row;
    profile.open = span;
    profile.open_stream = stream;
}

void kernel_profile_end_launch(void)
{
    if (!profile.open)
        return;
    if (!record_event(&profile.open->end, profile.open_stream)) {
        fail_profile("cannot end span");
        return;
    }
    profile.cards[profile.rows[profile.open->row].card].pending++;
    profile.open = NULL;
}

void kernel_profile_collect(uint32_t card)
{
    if (!profile.sampling || card >= KERNEL_PROFILE_CARDS)
        return;
    ProfileCard *spans = &profile.cards[card];
    for (uint32_t i = 0; i < spans->pending; i++) {
        float ms;
        if (profile.events.elapsed_ms(&ms, spans->spans[i].begin, spans->spans[i].end) != 0) {
            fail_profile("elapsed time unavailable");
            return;
        }
        KernelProfileRow *row = &profile.rows[spans->spans[i].row];
        row->launches++;
        row->total_ms += ms;
    }
    spans->pending = 0;
}

static int compare_slowest_first(const void *left, const void *right)
{
    double a = ((const KernelProfileRow *)left)->total_ms;
    double b = ((const KernelProfileRow *)right)->total_ms;
    return (a < b) - (a > b);
}

const KernelProfileRow *kernel_profile_rows(uint32_t *count)
{
    qsort(profile.rows, profile.row_count, sizeof profile.rows[0], compare_slowest_first);
    *count = profile.row_count;
    return profile.rows;
}

uint32_t kernel_profile_tokens(void)
{
    return profile.sampled;
}

void kernel_profile_write(FILE *out)
{
    uint32_t count;
    const KernelProfileRow *rows = kernel_profile_rows(&count);
    if (!profile.sampled)
        return;
    for (uint32_t i = 0; i < count; i++)
        fprintf(out,
                "{\"kernel\":\"%s\",\"gpu\":%u,\"grid\":[%u,%u],\"tokens\":%u,"
                "\"launches_per_token\":%.3f,\"us_per_token\":%.3f}\n",
                rows[i].name, rows[i].card, rows[i].grid_x, rows[i].grid_y, profile.sampled,
                (double)rows[i].launches / profile.sampled, rows[i].total_ms * 1000.0 / profile.sampled);
}

void kernel_profile_write_totals(FILE *out, uint32_t tokens)
{
    uint32_t count;
    const KernelProfileRow *rows = kernel_profile_rows(&count);
    if (!profile.sampled)
        return;
    for (uint32_t i = 0; i < count; i++)
        fprintf(out,
                "{\"kernel\":\"%s\",\"gpu\":%u,\"grid\":[%u,%u],\"tokens\":%u,"
                "\"launches\":%llu,\"ms\":%.3f}\n",
                rows[i].name, rows[i].card, rows[i].grid_x, rows[i].grid_y, tokens,
                (unsigned long long)rows[i].launches, rows[i].total_ms);
}
