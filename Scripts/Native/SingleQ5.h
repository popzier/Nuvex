#pragma once
// Include after ggml-cpu/repack.h on AArch64 with DOTPROD.
#include <arm_neon.h>
#include "SingleQ4.h"

namespace qwen_single5 {
// One activation row. As in ggml_gemv_q5_K_8x8_q8_K, n is a multiple
// of QK_K and cols is a multiple of 8. Preserve the original FMA order.
static inline void multiply(int n, float *dst, const void *vx, const void *vy, int cols) {
    const auto * w = static_cast<const block_q5_Kx8 *>(vx);
    const auto * a = static_cast<const block_q8_K *>(vy);
    const int blocks = n / QK_K;
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            const auto & y = a[b];
            float32x4_t factor[2], offset[2];
            // quantize_row_q8_K_ref leaves bsums untouched for an all-zero row.
            auto sums = y.d == 0.0f ? vdupq_n_s16(0)
                                    : vpaddq_s16(vld1q_s16(y.bsums), vld1q_s16(y.bsums + 8));
            for (int g = 0; g < 2; ++g) {
                const auto d = vreinterpret_f16_u16(vld1_u16(w->d + 4*g));
                const auto m = vreinterpret_f16_u16(vld1_u16(w->dmin + 4*g));
                factor[g] = vmulq_n_f32(vcvt_f32_f16(d), y.d);
                offset[g] = vmulq_n_f32(vcvt_f32_f16(m), y.d);
            }
            for (int s = 0; s < 4; ++s) {
                int32x4_t dots[2][4] = {};
                const auto low_mask = vdupq_n_u8(1 << (2*s));
                const auto high_mask = vdupq_n_u8(2 << (2*s));
                for (int i = 0; i < 4; ++i) {
                    const auto * base = y.qs + s*64 + (i & 2)*8;
                    const auto lv = vreinterpretq_s64_s8(vld1q_s8(base));
                    const auto hv = vreinterpretq_s64_s8(vld1q_s8(base + 32));
                    const auto lo = vreinterpretq_s8_s64(i & 1 ? vdupq_laneq_s64(lv,1) : vdupq_laneq_s64(lv,0));
                    const auto hi = vreinterpretq_s8_s64(i & 1 ? vdupq_laneq_s64(hv,1) : vdupq_laneq_s64(hv,0));
                    for (int j = 0; j < 4; ++j) {
                        const int k = 64*i + 16*j;
                        const auto q = vld1q_u8(w->qs + 256*s + k);
                        // Decode a signed weight q - 16. An unset fifth bit
                        // produces 0xff, so the high nibble becomes 0xf.
                        const auto h = vmvnq_u8(vld1q_u8(w->qh + k));
                        const auto bit0 = vtstq_u8(h, low_mask);
                        const auto bit1 = vtstq_u8(h, high_mask);
                        const auto qlo = vsliq_n_u8(q, bit0, 4);
                        const auto qhi = vsriq_n_u8(bit1, q, 4);
                        dots[0][j] = vdotq_s32(dots[0][j], vreinterpretq_s8_u8(qlo), lo);
                        dots[1][j] = vdotq_s32(dots[1][j], vreinterpretq_s8_u8(qhi), hi);
                    }
                }
                // Q5_K and Q4_K share the same 6-bit scale/min layout.
                int16x8_t sc[2], mn[2];
                qwen_single::unpack(w->scales + 24*s, sc, mn);
                // Restore 16 * sum(y) in int32 before applying each scale.
                // The maximum correction is 16 * 32 * 128, too large for int16.
                const auto correction = vshll_n_s16(vget_low_s16(sums), 4);
                for (int half = 0; half < 2; ++half) {
                    const auto restore = half ? vdupq_laneq_s32(correction, 1) : vdupq_laneq_s32(correction, 0);
                    for (int g = 0; g < 2; ++g) {
                        const auto packed = vpaddq_s32(dots[half][2*g], dots[half][2*g+1]);
                        const auto d = vaddq_s32(packed, restore);
                        const auto scale = vmovl_s16(g ? vget_high_s16(sc[half]) : vget_low_s16(sc[half]));
                        const auto dot = vcvtq_f32_s32(vmulq_s32(scale, d));
                        out[g] = vfmaq_f32(out[g], factor[g], dot);
                    }
                }
                // Keep the original Q5_K bias subtraction after every 64 inputs.
                auto b0 = vmull_laneq_s16(vget_low_s16(mn[0]), sums, 0);
                auto b1 = vmull_high_laneq_s16(mn[0], sums, 0);
                b0 = vmlal_laneq_s16(b0, vget_low_s16(mn[1]), sums, 1);
                b1 = vmlal_high_laneq_s16(b1, mn[1], sums, 1);
                out[0] = vmlsq_f32(out[0], offset[0], vcvtq_f32_s32(b0));
                out[1] = vmlsq_f32(out[1], offset[1], vcvtq_f32_s32(b1));
                sums = vextq_s16(sums, sums, 2);
            }
        }
        for (int g = 0; g < 2; ++g)
            vst1q_f32(dst + col + 4*g, out[g]);
    }
}
}
