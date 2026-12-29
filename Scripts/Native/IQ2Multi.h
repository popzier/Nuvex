#pragma once
#include "IQ2Shared.h"

// Three or four activations routed to the same IQ2_XXS expert. All outputs
// must be disjoint. Activations may alias, including all sharing one pointer.
static inline __attribute__((always_inline)) void
qwen_iq2_xxs_multi_impl(int nb, int nr, int inputs, float *const *dst, const block_iq2_xxs *__restrict x,
                        const void *const *vy) {
    const block_q8_K *y0 = (const block_q8_K *)vy[0], *y1 = (const block_q8_K *)vy[1];
    const block_q8_K *y2 = (const block_q8_K *)vy[2], *y3 = inputs == 4 ? (const block_q8_K *)vy[3] : y2;
    float *out0 = dst[0], *out1 = dst[1], *out2 = dst[2], *out3 = inputs == 4 ? dst[3] : NULL;
    for (int r = 0; r < nr; ++r) {
        float32x4_t sum = vdupq_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < nb; ++i) {
            const block_iq2_xxs *w = x + r * nb + i;
            uint64_t words[8];
            memcpy(words, w->qs, sizeof words);
            int32x4_t dots = vdupq_n_s32(0);
            // Finish each 32-weight group across all inputs before advancing.
            // This keeps the signed grids shared and the register pressure low.
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                const uint64_t ids = words[j];
                const int32x4_t a = qwen_iq2_rows32(ids, y0[i].qs + 32*j);
                const int32x4_t b = qwen_iq2_rows32(ids, y1[i].qs + 32*j);
                const int32x4_t c = qwen_iq2_rows32(ids, y2[i].qs + 32*j);
                const int32x4_t d = inputs == 4 ? qwen_iq2_rows32(ids, y3[i].qs + 32*j) : c;
                const int32x4_t v = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
                dots = vmlaq_n_s32(dots, v, (ids >> 59) | 1);
            }
            float16_t scale;
            memcpy(&scale, &w->d, sizeof scale);
            const float32x4_t factors = {y0[i].d, y1[i].d, y2[i].d, y3[i].d};
            const float32x4_t sc = vmulq_n_f32(factors, (float)scale);
            sum = vfmaq_f32(sum, sc, vcvtq_n_f32_s32(dots, 1));
        }
        sum = vmulq_n_f32(sum, 0.25f);
        out0[r] = vgetq_lane_f32(sum, 0);
        out1[r] = vgetq_lane_f32(sum, 1);
        out2[r] = vgetq_lane_f32(sum, 2);
        if (inputs == 4) out3[r] = vgetq_lane_f32(sum, 3);
    }
}

void qwen_iq2_xxs_multi(int nb, int nr, int inputs, float *const *dst, const void *vx, const void *const *vy);
void qwen_iq2_xxs_multi(int nb, int nr, int inputs, float *const *dst, const void *vx, const void *const *vy) {
    const block_iq2_xxs *x = (const block_iq2_xxs *)vx;
    if (inputs == 3) {
        qwen_iq2_xxs_multi_impl(nb, nr, 3, dst, x, vy);
    } else if (inputs == 4) {
        qwen_iq2_xxs_multi_impl(nb, nr, 4, dst, x, vy);
    }
}
