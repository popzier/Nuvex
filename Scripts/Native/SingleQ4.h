#pragma once
// Include after ggml-cpu/repack.h on AArch64 with DOTPROD.
#include <arm_neon.h>

namespace qwen_single {
// Decode 2 adjacent 12-byte records, one for each 32-element sub-block.
// The top two bits of each base byte belong to columns 4..7.
static inline void unpack(const uint8_t *p, int16x8_t *sc, int16x8_t *mn) {
    const auto low = vcombine_u8(vld1_u8(p), vld1_u8(p + 12));
    // Load bytes 8..23 only. Duplicate the four packed bytes per record
    // and place the desired nibble at the top of each byte before SRI.
    const uint8x16_t idx = {0,1,2,3,0,1,2,3,12,13,14,15,12,13,14,15};
    const auto tail = vqtbl1q_u8(vld1q_u8(p + 8), idx);
    const int8x16_t shift = {4,4,4,4,0,0,0,0,4,4,4,4,0,0,0,0};
    const auto upper = vshlq_u8(tail, shift);
    const auto hi = vsriq_n_u8(vshrq_n_u8(low, 2), upper, 4);
    const auto pair = vzipq_u32(vreinterpretq_u32_u8(vandq_u8(low, vdupq_n_u8(63))), vreinterpretq_u32_u8(hi));
    for (int i = 0; i < 2; ++i) {
        const auto sm = vreinterpretq_u8_u32(pair.val[i]);
        sc[i] = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(sm)));
        mn[i] = vreinterpretq_s16_u16(vmovl_high_u8(sm));
    }
}

// One activation row. As in ggml_gemv_q4_K_8x8_q8_K, n is a multiple
// of QK_K and cols is a multiple of 8. Preserve the original FMA order.
static inline void multiply(int n, float *dst, const void *vx, const void *vy, int cols) {
    const auto * w = static_cast<const block_q4_Kx8 *>(vx);
    const auto * a = static_cast<const block_q8_K *>(vy);
    const int blocks = n / QK_K;
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            const auto & y = a[b];
            float32x4_t factor[2], offset[2];
            int32x4_t bias[2] = {};
            auto sums = vpaddq_s16(vld1q_s16(y.bsums), vld1q_s16(y.bsums + 8));
            for (int g = 0; g < 2; ++g) {
                const auto d = vreinterpret_f16_u16(vld1_u16(w->d + 4*g));
                const auto m = vreinterpret_f16_u16(vld1_u16(w->dmin + 4*g));
                factor[g] = vmulq_n_f32(vcvt_f32_f16(d), y.d);
                offset[g] = vmulq_n_f32(vcvt_f32_f16(m), y.d);
            }
            for (int s = 0; s < 4; ++s) {
                int16x8_t sc[2], mn[2];
                unpack(w->scales + 24*s, sc, mn);
                int32x4_t dots[2][4] = {};
                // Reuse each 8-byte activation slice for all four column pairs.
                for (int i = 0; i < 4; ++i) {
                    const auto * base = y.qs + s*64 + (i & 2)*8;
                    const auto lv = vreinterpretq_s64_s8(vld1q_s8(base));
                    const auto hv = vreinterpretq_s64_s8(vld1q_s8(base + 32));
                    const auto lo = vreinterpretq_s8_s64(i & 1 ? vdupq_laneq_s64(lv,1) : vdupq_laneq_s64(lv,0));
                    const auto hi = vreinterpretq_s8_s64(i & 1 ? vdupq_laneq_s64(hv,1) : vdupq_laneq_s64(hv,0));
                    for (int j = 0; j < 4; ++j) {
                        const auto q = vld1q_u8(w->qs + 256*s + 64*i + 16*j);
                        dots[0][j] = vdotq_s32(dots[0][j], vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))), lo);
                        dots[1][j] = vdotq_s32(dots[1][j], vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), hi);
                    }
                }
                for (int half = 0; half < 2; ++half) {
                    for (int g = 0; g < 2; ++g) {
                        const auto d = vpaddq_s32(dots[half][2*g], dots[half][2*g+1]);
                        const auto scale = vmovl_s16(g ? vget_high_s16(sc[half]) : vget_low_s16(sc[half]));
                        const auto dot = vcvtq_f32_s32(vmulq_s32(scale, d));
                        out[g] = vfmaq_f32(out[g], factor[g], dot);
                    }
                }
                bias[0] = vmlal_laneq_s16(bias[0], vget_low_s16(mn[0]), sums, 0);
                bias[1] = vmlal_high_laneq_s16(bias[1], mn[0], sums, 0);
                bias[0] = vmlal_laneq_s16(bias[0], vget_low_s16(mn[1]), sums, 1);
                bias[1] = vmlal_high_laneq_s16(bias[1], mn[1], sums, 1);
                // Bring the next two sub-block sums into lanes 0 and 1.
                sums = vextq_s16(sums, sums, 2);
            }
            for (int g = 0; g < 2; ++g)
                out[g] = vmlsq_f32(out[g], vcvtq_f32_s32(bias[g]), offset[g]);
        }
        for (int g = 0; g < 2; ++g)
            vst1q_f32(dst + col + 4*g, out[g]);
    }
}
}
