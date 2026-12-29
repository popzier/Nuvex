#pragma once
// Q4_Kx8 times two contiguous Q8_K rows. Each I8MM instruction uses
// 2 weight columns and 2 activation rows. Reuse the unpacked low and
// high nibbles for both rows while preserving b13721's FMA order.
#include <arm_neon.h>

namespace qwen_pair {
static inline void unpack(const uint8_t * p, int16x8_t & scales, int16x8_t & mins) {
    const uint8x8_t low = vld1_u8(p);
    const uint8x8_t tail = vld1_u8(p + 4);
    const uint8x8_t upper = vbsl_u8(vcreate_u8(0x00000000ffffffffULL),
                                    vext_u8(tail, tail, 4), vshr_n_u8(tail, 4));
    const uint8x8_t hi = vorr_u8(vand_u8(vshr_n_u8(low, 2), vdup_n_u8(48)),
                                 vand_u8(upper, vdup_n_u8(15)));
    const uint32x2x2_t out = vzip_u32(vreinterpret_u32_u8(vand_u8(low, vdup_n_u8(63))),
                                       vreinterpret_u32_u8(hi));
    scales = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(out.val[0])));
    mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(out.val[1])));
}

static inline void multiply(int n, float * dst, size_t stride, const void * vx, const void * vy, int cols) {
    const auto * w = static_cast<const block_q4_Kx8 *>(vx);
    const auto * a = static_cast<const block_q8_K *>(vy);
    const int blocks = n / QK_K;
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[2][2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            const block_q8_K & y0 = a[b], & y1 = a[b + blocks];
            float32x4_t factor[2][2], offset[2][2];
            int32x4_t bias[2][2] = {};
            int16_t sums[2][8];
            for (int r = 0; r < 2; ++r) {
                const auto & y = r == 0 ? y0 : y1;
                vst1q_s16(sums[r], vpaddq_s16(vld1q_s16(y.bsums), vld1q_s16(y.bsums + 8)));
                for (int g = 0; g < 2; ++g) {
                    const auto d = vreinterpret_f16_u16(vld1_u16(w->d + 4*g));
                    const auto m = vreinterpret_f16_u16(vld1_u16(w->dmin + 4*g));
                    factor[r][g] = vmulq_n_f32(vcvt_f32_f16(d), y.d);
                    offset[r][g] = vmulq_n_f32(vcvt_f32_f16(m), y.d);
                }
            }
            for (int s = 0; s < 4; ++s) {
                int32x4_t dots[2][4] = {};
                for (int i = 0; i < 4; ++i) {
                    const int base = s*64 + i*8;
                    const int8x16_t lo = vcombine_s8(vld1_s8(y0.qs+base), vld1_s8(y1.qs+base));
                    const int8x16_t hi = vcombine_s8(vld1_s8(y0.qs+base+32), vld1_s8(y1.qs+base+32));
                    for (int j = 0; j < 4; ++j) {
                        const auto q = vld1q_u8(w->qs + 256*s + 64*i + 16*j);
                        dots[0][j] = vmmlaq_s32(dots[0][j], vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))), lo);
                        dots[1][j] = vmmlaq_s32(dots[1][j], vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), hi);
                    }
                }
                for (int half = 0; half < 2; ++half) {
                    int16x8_t sc, mn;
                    unpack(w->scales + 24*s + 12*half, sc, mn);
                    for (int g = 0; g < 2; ++g) {
                        const auto d = vuzpq_s32(dots[half][2*g], dots[half][2*g+1]);
                        const auto scale = vmovl_s16(g ? vget_high_s16(sc) : vget_low_s16(sc));
                        const auto min = g ? vget_high_s16(mn) : vget_low_s16(mn);
                        for (int r = 0; r < 2; ++r) {
                            const auto dot = vcvtq_f32_s32(vmulq_s32(scale, d.val[r]));
                            out[r][g] = vfmaq_f32(out[r][g], factor[r][g], dot);
                            bias[r][g] = vmlal_n_s16(bias[r][g], min, sums[r][2*s+half]);
                        }
                    }
                }
            }
            for (int r = 0; r < 2; ++r)
                for (int g = 0; g < 2; ++g)
                    out[r][g] = vmlsq_f32(out[r][g], vcvtq_f32_s32(bias[r][g]), offset[r][g]);
        }
        for (int r = 0; r < 2; ++r)
            for (int g = 0; g < 2; ++g)
                vst1q_f32(dst + r*stride + col + 4*g, out[r][g]);
    }
}
}
