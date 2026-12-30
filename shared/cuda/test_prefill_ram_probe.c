/* Exercise the diagnostic wrappers without CUDA or a model. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

extern void __wrap_moe_reset(void);
extern void __wrap_moe_begin(unsigned phase);
extern void __wrap_prefill_yield_memcpy(void *, const void *, uint64_t);

static unsigned copies, probes, resets, grants;

void __real_moe_reset(void) { ++resets; }
void __real_moe_begin(unsigned phase) { (void)phase; ++grants; }
void __real_prefill_yield_memcpy(void *dst, const void *src, uint64_t bytes)
{
    ++copies;
    memcpy(dst, src, bytes);
}

int expert_ram_bundle_in_ram(const void *source)
{
    ++probes;
    return *(const unsigned char *)source;
}

static void stage(unsigned char resident)
{
    unsigned char destination = !resident;
    __wrap_prefill_yield_memcpy(&destination, &resident, 1);
    assert(destination == resident);
}

static void test_cancelled_grant_does_not_leak_into_next_prefill(void)
{
    __wrap_moe_reset();
    __wrap_moe_begin(0);
    stage(1);
    __wrap_moe_reset();
    __wrap_moe_begin(0);
    stage(0);
    __wrap_moe_begin(160);
    assert(resets == 2 && grants == 3);
}

static void test_multiple_grants_report_once_and_exclude_decode(void)
{
    __wrap_moe_reset();
    unsigned before = probes;
    __wrap_moe_begin(0);
    stage(1);
    __wrap_moe_begin(0);
    stage(0);
    __wrap_moe_begin(160);
    stage(1);
    __wrap_moe_begin(160);
    assert(probes - before == 2);
}

int main(void)
{
    FILE *report = tmpfile();
    assert(report && dup2(fileno(report), STDERR_FILENO) == STDERR_FILENO);
    test_cancelled_grant_does_not_leak_into_next_prefill();
    test_multiple_grants_report_once_and_exclude_decode();
    assert(copies == 5);
    rewind(report);
    char row[128];
    assert(fgets(row, sizeof row, report));
    assert(!strcmp(row, "{\"ram_hits\":0,\"staged_bundles\":1}\n"));
    assert(fgets(row, sizeof row, report));
    assert(!strcmp(row, "{\"ram_hits\":1,\"staged_bundles\":2}\n"));
    assert(!fgets(row, sizeof row, report));
    fclose(report);
    return 0;
}
