/* Exercise the production scratch bindings without allocating a CUDA context. */
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

extern uint32_t g_cfg_topk, g_cfg_moe_inter, g_cfg_sh_inter;
extern float *g_d_pf_attn_out, *g_d_pf_moe_act, *g_d_pf_qkv;
extern uint64_t prefill_attention_width(uint32_t value_width, uint32_t query_width);
extern void prefill_quant_grid(uint32_t rows, uint32_t *grid_y, uint32_t *grid_z);
extern void prefill_bind_aliases(void);

#ifdef TEST_Q4_DECODE_SCRATCH
extern uintptr_t g_d_h, g_d_hnorm, g_d_idx_topk_groups, g_d_ple_emb;
extern uintptr_t g_d_lin_ssm, g_d_kq_caches;
extern uintptr_t peer_decode[];
extern void swap_q4_decode_scratch(void);

static void test_decode_switch_moves_only_temporary_vectors(void) {
    const size_t last = ((uintptr_t)&g_d_idx_topk_groups - (uintptr_t)&g_d_h) / sizeof(uintptr_t);
    g_d_h = 11;
    g_d_hnorm = 12;
    g_d_idx_topk_groups = 13;
    g_d_ple_emb = 14;
    g_d_lin_ssm = 15;
    g_d_kq_caches = 16;
    peer_decode[1] = 22;
    peer_decode[last] = 23;
    swap_q4_decode_scratch();
    assert(g_d_hnorm == 22 && g_d_idx_topk_groups == 23);
    assert(g_d_h == 11 && g_d_ple_emb == 14);
    assert(g_d_lin_ssm == 15 && g_d_kq_caches == 16);
    swap_q4_decode_scratch();
    assert(g_d_hnorm == 12 && g_d_idx_topk_groups == 13);
    assert(peer_decode[1] == 22 && peer_decode[last] == 23);
}
#endif

static void test_later_wave_preserves_earlier_scattered_output(void) {
    enum { HIDDEN = 2560, INTER = 640, PICKS = 8 };
    static float outputs[PICKS * HIDDEN], scratch[PICKS * INTER];
    g_d_pf_qkv = outputs;
    g_d_pf_attn_out = scratch;
    prefill_bind_aliases();

    /* The first expert scatters to original pick 0. The next expert writes
     * sorted activation row 1, which lies inside pick 0 if the buffers alias. */
    for (unsigned i = 0; i < HIDDEN; ++i)
        g_d_pf_qkv[i] = 1.0f;
    for (unsigned i = 0; i < INTER; ++i)
        g_d_pf_moe_act[INTER + i] = 2.0f;
    for (unsigned i = 0; i < HIDDEN; ++i)
        assert(outputs[i] == 1.0f);
}

static void test_scratch_fits_all_sorted_activations(void) {
    g_cfg_topk = 8;
    g_cfg_moe_inter = 640;
    g_cfg_sh_inter = 1024;
    assert(prefill_attention_width(1024, 2048) == 5120);
}

static void test_larger_attention_and_shared_projections_still_fit(void) {
    g_cfg_topk = 8;
    g_cfg_moe_inter = 640;
    g_cfg_sh_inter = 1024;
    assert(prefill_attention_width(6144, 4096) == 6144);
    assert(prefill_attention_width(4096, 8192) == 8192);
    g_cfg_sh_inter = 6144;
    assert(prefill_attention_width(4096, 8192) == 12288);
}

static void test_quantize_grid_keeps_short_rows_on_y(void) {
    uint32_t grid_y = 0, grid_z = 0;
    prefill_quant_grid(4096 * 10, &grid_y, &grid_z);
    assert(grid_y == 40960);
    assert(grid_z == 1);
}

static void test_quantize_grid_spills_8192_chunk_rows_into_z(void) {
    uint32_t grid_y = 0, grid_z = 0;
    prefill_quant_grid(8192 * 10, &grid_y, &grid_z);
    assert(grid_y == 65535);
    assert(grid_z == 2);
    assert(grid_y * (grid_z - 1) < 8192 * 10);
    assert(grid_y * grid_z >= 8192 * 10);
}

int main(void) {
#ifdef TEST_Q4_DECODE_SCRATCH
    test_decode_switch_moves_only_temporary_vectors();
#endif
    test_later_wave_preserves_earlier_scattered_output();
    test_scratch_fits_all_sorted_activations();
    test_larger_attention_and_shared_projections_still_fit();
    test_quantize_grid_keeps_short_rows_on_y();
    test_quantize_grid_spills_8192_chunk_rows_into_z();
    return 0;
}
