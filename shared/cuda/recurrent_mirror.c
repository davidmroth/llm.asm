#include "recurrent_mirror.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ALIGNMENT = 256 };

void recurrent_mirror_init(RecurrentMirror *mirror, const MirrorLayout *layout, const MirrorCopies *copies)
{
    memset(mirror, 0, sizeof *mirror);
    mirror->layout = *layout;
    mirror->copies = *copies;
}

static uint64_t span(const RecurrentMirror *mirror, int region)
{
    return mirror->layout.regions[region].stride * (mirror->layout.layers - mirror->first_layer);
}

static uint64_t home_start(const RecurrentMirror *mirror, int region)
{
    const MirrorRegion *r = &mirror->layout.regions[region];
    return r->home + r->stride * mirror->first_layer;
}

bool recurrent_mirror_acquire(RecurrentMirror *mirror, uint32_t first_layer)
{
    if (mirror->held)
        return true;
    if (!mirror->layout.scratch || first_layer >= mirror->layout.layers)
        return false;
    mirror->first_layer = first_layer;
    uint64_t used = 0;
    for (int i = 0; i < MIRROR_REGIONS; i++) {
        mirror->local[i] = mirror->layout.scratch + used;
        used += (span(mirror, i) + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
    }
    if (used > mirror->layout.scratch_bytes)
        return false;
    for (int i = 0; i < MIRROR_REGIONS; i++)
        mirror->copies.copy(mirror->local[i], home_start(mirror, i), span(mirror, i));
    mirror->used = used;
    mirror->held = true;
    return true;
}

uint64_t recurrent_mirror_resolve(const RecurrentMirror *mirror, int region, uint64_t home)
{
    if (!mirror->held)
        return home;
    uint64_t offset = home - home_start(mirror, region);
    if (home < home_start(mirror, region) || offset >= span(mirror, region)) {
        fprintf(stderr, "recurrent mirror: address outside the mirrored layers\n");
        abort();
    }
    return mirror->local[region] + offset;
}

void recurrent_mirror_release(RecurrentMirror *mirror)
{
    if (!mirror->held)
        return;
    for (int i = 0; i < MIRROR_REGIONS; i++)
        mirror->copies.copy(home_start(mirror, i), mirror->local[i], span(mirror, i));
    mirror->copies.clear(mirror->layout.scratch, mirror->used);
    mirror->held = false;
}
