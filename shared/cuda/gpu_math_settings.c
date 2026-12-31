#include "gpu_math_settings.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "launch_router.h"
#include "prefill_router.h"

static const char *const names[FEATURE_COUNT] = {
    "local_state", "local_residual", "project", "mixer", "linear",
    "router", "shared", "attention", "argmax"};

static const char *const prefill_names[PREFILL_FEATURE_COUNT] = {
    "scores", "project", "experts", "conv", "select", "attention"};

typedef struct FeatureSet {
    const char *const *names;
    int count;
} FeatureSet;

static const FeatureSet decode_set = {names, FEATURE_COUNT};
static const FeatureSet prefill_set = {prefill_names, PREFILL_FEATURE_COUNT};

const char *gpu_math_feature_name(int index) { return names[index]; }

static uint32_t find_feature(const FeatureSet *set, const char *name)
{
    for (int i = 0; i < set->count; i++)
        if (strcmp(set->names[i], name) == 0)
            return 1u << i;
    return 0;
}

static bool parse_interval(const char *digits, uint32_t *every)
{
    char *end;
    errno = 0;
    unsigned long value = strtoul(digits, &end, 10);
    if (*digits < '0' || *digits > '9' || *end || errno || value > 1000000)
        return false;
    *every = (uint32_t)value;
    return true;
}

static bool apply_entry(const FeatureSet *set, const char *entry, uint32_t all, GpuMathSettings *settings)
{
    static const char profile[] = "profile=";
    if (strcmp(entry, "all") == 0) {
        settings->features = all;
        return true;
    }
    if (strcmp(entry, "none") == 0) {
        settings->features = 0;
        return true;
    }
    if (strncmp(entry, profile, sizeof profile - 1) == 0)
        return parse_interval(entry + sizeof profile - 1, &settings->profile_every);
    bool remove = entry[0] == '-';
    uint32_t feature = find_feature(set, entry + remove);
    if (!feature)
        return false;
    settings->features = remove ? settings->features & ~feature : settings->features | feature;
    return true;
}

static bool parse_settings(const FeatureSet *set, const char *text, uint32_t all, GpuMathSettings *settings)
{
    char buffer[256];
    if (strlen(text) >= sizeof buffer)
        return false;
    strcpy(buffer, text);
    GpuMathSettings parsed = *settings;
    for (char *entry = strtok(buffer, ", \t\r\n"); entry; entry = strtok(NULL, ", \t\r\n"))
        if (!apply_entry(set, entry, all, &parsed))
            return false;
    *settings = parsed;
    return true;
}

static bool load_settings(const FeatureSet *set, const char *text, const char *path, uint32_t all, GpuMathSettings *settings)
{
    if (!path || !*path)
        return !text || parse_settings(set, text, all, settings);
    char buffer[256];
    FILE *file = fopen(path, "r");
    if (!file)
        return false;
    size_t length = fread(buffer, 1, sizeof buffer - 1, file);
    bool complete = feof(file) != 0;
    fclose(file);
    buffer[length] = '\0';
    return complete && parse_settings(set, buffer, all, settings);
}

bool gpu_math_parse(const char *text, uint32_t all, GpuMathSettings *settings)
{
    return parse_settings(&decode_set, text, all, settings);
}

bool gpu_math_load(const char *text, const char *path, uint32_t all, GpuMathSettings *settings)
{
    return load_settings(&decode_set, text, path, all, settings);
}

bool prefill_math_parse(const char *text, uint32_t all, GpuMathSettings *settings)
{
    return parse_settings(&prefill_set, text, all, settings);
}

bool prefill_math_load(const char *text, const char *path, uint32_t all, GpuMathSettings *settings)
{
    return load_settings(&prefill_set, text, path, all, settings);
}
