/* Exercise the real NASM writer with host buffers in place of CUDA memory. */
#include <assert.h>
#include <stdint.h>
#include <string.h>

extern unsigned char g_layer_dump;
extern void layer_dump_set_origin(uint32_t position);
extern void layer_dump_serial(unsigned layer, unsigned stage, const void *base, unsigned width);
extern void layer_dump_prefill(unsigned layer, unsigned stage, const void *base, unsigned width);

uint32_t g_pos_host, g_pf_start_pos, g_pf_B, split_layer = 24;
void *g_stream;
static int synchronized;

void cuda_stream_sync(void *stream)
{
    assert(stream == g_stream);
    synchronized = 1;
}

void cuda_dtoh(void *target, const void *source, size_t bytes)
{
    assert(synchronized);
    synchronized = 0;
    memcpy(target, source, bytes);
}

int main(void)
{
    const float rows[9][3] = {{1, 2, 3}, [4] = {4, 5, 6}};
    const uint32_t routes[9][2] = {{7, 9}, [4] = {10, 12}};
    g_layer_dump = 1;
    g_pf_B = 9;
    layer_dump_prefill(0, 'A', rows, 3);
    layer_dump_set_origin(4096);
    g_pos_host = 4097;
    layer_dump_serial(0, 'A', rows, 3);
    for (unsigned group = 0; group < 2; ++group) {
        unsigned row = group ? 4 : 0;
        g_pf_start_pos = 4096 + group * g_pf_B;
        g_pos_host = g_pf_start_pos + row;
        layer_dump_serial(47, 'A', rows[row], 3);
        layer_dump_prefill(47, 'A', rows, 3);
        layer_dump_serial(47, 'R', routes[row], 2);
        layer_dump_prefill(47, 'R', routes, 2);
    }
    return 0;
}
