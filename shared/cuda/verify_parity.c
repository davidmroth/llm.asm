#include "verify_parity.h"

unsigned char g_verify_serial_dense;
uint64_t g_verify_dense_x;

int verify_serial_dense_allowed(unsigned batch)
{
    return batch > 0 && batch <= VERIFY_SERIAL_DENSE_MAX_BATCH;
}

int verify_pack_gated_q8(unsigned head_dim)
{
    /* Packed Q8 is only for Tensor Core prefill. Serial-dense verify
     * re-reads the gated FP32 row and quantizes it with the decode layout. */
    if (g_verify_serial_dense)
        return 0;
    return head_dim != 0 && (head_dim & 31u) == 0;
}

void verify_serial_dense_begin(void)
{
    g_verify_serial_dense = 1;
    g_verify_dense_x = 0;
}

void verify_serial_dense_end(void)
{
    g_verify_serial_dense = 0;
    g_verify_dense_x = 0;
}

void verify_remember_dense_x(uint64_t rows)
{
    g_verify_dense_x = rows;
}
