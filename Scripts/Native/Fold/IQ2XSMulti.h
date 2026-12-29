#pragma once
#include "IQ2Shared.h"

// IQ2_XS down projection. Decode each signed grid just once for 3 or 4
// activation rows. Keep each row in its own lane, with the original block
// order of FP32 FMAs. The input pointers can repeat, the outputs cannot.
static inline __attribute__((always_inline)) void
qwen_iq2_xs_multi_impl(int nb, int nr, int inputs, float *const *dst, const block_iq2_xs *__restrict x,
                       const void *const *vy) {
    const block_q8_K *y0 = (const block_q8_K *)vy[0], *y1 = (const block_q8_K *)vy[1];
    const block_q8_K *y2 = (const block_q8_K *)vy[2], *y3 = inputs == 4 ? (const block_q8_K *)vy[3] : y2;
    float *out0 = dst[0], *out1 = dst[1], *out2 = dst[2], *out3 = inputs == 4 ? dst[3] : NULL;
    for (int r = 0; r < nr; ++r) {
        float32x4_t sum = vdupq_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < nb; ++i) {
            const block_iq2_xs *w = x + r * nb + i;
            const uint8x8_t s = vld1_u8(w->scales);
            const uint8x8x2_t parts = vzip_u8(vand_u8(s, vdup_n_u8(15)), vshr_n_u8(s, 4));
            const uint8x16_t scs = vorrq_u8(vshlq_n_u8(vcombine_u8(parts.val[0], parts.val[1]), 1), vdupq_n_u8(1));
            const int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(scs)));
            const int16x8_t hi = vreinterpretq_s16_u16(vmovl_high_u8(scs));
            const int32x4_t mult[4] = {vmovl_s16(vget_low_s16(lo)), vmovl_high_s16(lo),
                                       vmovl_s16(vget_low_s16(hi)), vmovl_high_s16(hi)};
            int32x4_t acc[4] = {0};
            const int8_t *act[4] = { y0[i].qs, y1[i].qs, y2[i].qs, y3[i].qs };
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
#pragma clang loop unroll(full)
                for (int k = 0; k < inputs; ++k) {
                    const int32x4_t v = qwen_iq2_xs_rows64(w->qs + 8*j, act[k] + 64*j);
                    acc[k] = vmlaq_s32(acc[k], v, mult[j]);
                }
            }
            const int32x4_t dots = vpaddq_s32(vpaddq_s32(acc[0], acc[1]), vpaddq_s32(acc[2], inputs == 4 ? acc[3] : acc[2]));
            float16_t scale;
            memcpy(&scale, &w->d, sizeof scale);
            const float32x4_t factors = {y0[i].d, y1[i].d, y2[i].d, y3[i].d};
            const float32x4_t sc = vmulq_n_f32(factors, (float)scale);
            sum = vfmaq_f32(sum, sc, vcvtq_f32_s32(dots));
        }
        sum = vmulq_n_f32(sum, 0.125f);
        out0[r] = vgetq_lane_f32(sum, 0);
        out1[r] = vgetq_lane_f32(sum, 1);
        out2[r] = vgetq_lane_f32(sum, 2);
        if (inputs == 4) out3[r] = vgetq_lane_f32(sum, 3);
    }
}

void qwen_iq2_xs_multi(int nb, int nr, int inputs, float *const *dst, const void *vx, const void *const *vy);
void qwen_iq2_xs_multi(int nb, int nr, int inputs, float *const *dst, const void *vx, const void *const *vy) {
    const block_iq2_xs *x = (const block_iq2_xs *)vx;
    if (inputs == 3) {
        qwen_iq2_xs_multi_impl(nb, nr, 3, dst, x, vy);
    } else if (inputs == 4) {
        qwen_iq2_xs_multi_impl(nb, nr, 4, dst, x, vy);
    }
}
