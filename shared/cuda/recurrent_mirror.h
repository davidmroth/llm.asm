#ifndef RECURRENT_MIRROR_H
#define RECURRENT_MIRROR_H

#include <stdbool.h>
#include <stdint.h>

enum { MIRROR_REGIONS = 2 };

/* A run of equally sized per-layer states on the home card. */
typedef struct MirrorRegion {
    uint64_t home;
    uint64_t stride;
} MirrorRegion;

typedef struct MirrorLayout {
    MirrorRegion regions[MIRROR_REGIONS];
    uint32_t layers;
    uint64_t scratch;
    uint64_t scratch_bytes;
} MirrorLayout;

/* Copies on the borrowing card. Nonzero results abort the process. */
typedef struct MirrorCopies {
    void (*copy)(uint64_t target, uint64_t source, uint64_t bytes);
    void (*clear)(uint64_t target, uint64_t bytes);
} MirrorCopies;

/* Keeps the borrowing card's recurrent layers in its own idle scratch. */
typedef struct RecurrentMirror {
    MirrorLayout layout;
    MirrorCopies copies;
    uint64_t local[MIRROR_REGIONS];
    uint64_t used;
    uint32_t first_layer;
    bool held;
} RecurrentMirror;

void recurrent_mirror_init(RecurrentMirror *mirror, const MirrorLayout *layout, const MirrorCopies *copies);
/* Copies layers [first_layer, layers) into scratch. False when they do not fit. */
bool recurrent_mirror_acquire(RecurrentMirror *mirror, uint32_t first_layer);
/* Address to use for `home`, which must lie inside a mirrored layer. */
uint64_t recurrent_mirror_resolve(const RecurrentMirror *mirror, int region, uint64_t home);
/* Writes the layers back and clears the borrowed scratch. */
void recurrent_mirror_release(RecurrentMirror *mirror);

#endif
