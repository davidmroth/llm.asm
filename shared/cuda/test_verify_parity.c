#include "verify_parity.h"

#include <assert.h>
#include <stdio.h>

static void test_it_allows_only_grouped_verify_batches(void)
{
    assert(!verify_serial_dense_allowed(0));
    assert(verify_serial_dense_allowed(1));
    assert(verify_serial_dense_allowed(9));
    assert(!verify_serial_dense_allowed(10));
    assert(!verify_serial_dense_allowed(32));
}

static void test_it_keeps_gated_fp32_rows_during_serial_dense_verify(void)
{
    verify_serial_dense_end();
    assert(verify_pack_gated_q8(128));
    assert(!verify_pack_gated_q8(127));
    assert(!verify_pack_gated_q8(0));

    verify_serial_dense_begin();
    assert(!verify_pack_gated_q8(128));
    verify_serial_dense_end();
    assert(verify_pack_gated_q8(128));
}

static void test_it_arms_serial_dense_math_only_while_verifying(void)
{
    verify_serial_dense_end();
    assert(!g_verify_serial_dense);
    assert(g_verify_dense_x == 0);

    verify_serial_dense_begin();
    assert(g_verify_serial_dense);
    verify_remember_dense_x(0x1000);
    assert(g_verify_dense_x == 0x1000);

    verify_serial_dense_end();
    assert(!g_verify_serial_dense);
    assert(g_verify_dense_x == 0);
}

int main(void)
{
    test_it_allows_only_grouped_verify_batches();
    test_it_keeps_gated_fp32_rows_during_serial_dense_verify();
    test_it_arms_serial_dense_math_only_while_verifying();
    puts("verify serial-dense policy ok");
    return 0;
}
