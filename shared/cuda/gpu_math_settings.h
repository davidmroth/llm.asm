#ifndef GPU_MATH_SETTINGS_H
#define GPU_MATH_SETTINGS_H

#include <stdbool.h>
#include <stdint.h>

typedef struct GpuMathSettings {
    uint32_t features;
    /* Profile one token in this many. Zero disables profiling. */
    uint32_t profile_every;
} GpuMathSettings;

/* Parses comma-separated feature names. "all" and "none" reset the set, a
 * leading '-' removes one feature and "profile=N" enables profiling.
 * Returns false and leaves `settings` unchanged on an unknown entry. */
bool gpu_math_parse(const char *text, uint32_t all, GpuMathSettings *settings);
/* Reads settings from `path` when given, otherwise from `text`. */
bool gpu_math_load(const char *text, const char *path, uint32_t all, GpuMathSettings *settings);
const char *gpu_math_feature_name(int index);
/* The same syntax over the prefill feature names. */
bool prefill_math_parse(const char *text, uint32_t all, GpuMathSettings *settings);
bool prefill_math_load(const char *text, const char *path, uint32_t all, GpuMathSettings *settings);

#endif
