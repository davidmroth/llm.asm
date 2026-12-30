#ifndef VERIFY_PARITY_H
#define VERIFY_PARITY_H

#include <stdint.h>

enum { VERIFY_SERIAL_DENSE_MAX_BATCH = 9 };

extern unsigned char g_verify_serial_dense;
extern uint64_t g_verify_dense_x;

int verify_serial_dense_allowed(unsigned batch);
int verify_pack_gated_q8(unsigned head_dim);
void verify_serial_dense_begin(void);
void verify_serial_dense_end(void);
void verify_remember_dense_x(uint64_t rows);

#endif
