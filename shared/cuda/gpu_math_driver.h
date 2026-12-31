#ifndef GPU_MATH_DRIVER_H
#define GPU_MATH_DRIVER_H

#include <stdint.h>

/* Mirrors LAUNCH_* in cuda_driver.inc. */
typedef struct LaunchConfig {
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t shared;
    void **params;
    void *stream;
} LaunchConfig;
_Static_assert(sizeof(LaunchConfig) == 48, "LaunchConfig layout");

void cuda_launch(void *function, const LaunchConfig *config);
void *cuda_load_ptx_mod_raw(const char *ptx);
void *cuda_get_fn_raw(void *module, const char *name);
int cuEventCreate(void **event, unsigned flags);
int cuEventRecord(void *event, void *stream);
int cuEventElapsedTime(float *ms, void *begin, void *end);

extern uint32_t pf_installed;

#endif
