#pragma once
// Include after ggml-cpu/repack.h on AArch64 with DOTPROD.
#include <arm_neon.h>
#include <type_traits>
#include <cstring>
#include "SingleQ4.h"

namespace qwen_lane {
// Four-byte column interleave. Six-bit scales occupy the low six bits
// of the first 16 bytes. Their top bits and the last eight bytes store mins.
static inline void unpack(const uint8_t *p, int16x8_t *sc, int16x8_t *mn) {
    const auto x = vld1q_u8(p);
    const auto l = vld1_u8(p + 16);
    const auto scales = vandq_u8(x, vdupq_n_u8(63));
    const auto mins = vsriq_n_u8(vshrq_n_u8(x, 2), vcombine_u8(vshl_n_u8(l, 4), l), 4);
    sc[0] = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(scales)));
    sc[1] = vreinterpretq_s16_u16(vmovl_high_u8(scales));
    mn[0] = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins)));
    mn[1] = vreinterpretq_s16_u16(vmovl_high_u8(mins));
}
static inline void recompress(block_q4_Kx8 &w) {
    for (int s = 0; s < 4; s++) {
        auto p = w.scales + s * 24;
        int16x8_t sc[2], mn[2];
        qwen_single::unpack(p, sc, mn);
        auto m0 = vmovn_u16(vreinterpretq_u16_s16(mn[0])), m1 = vmovn_u16(vreinterpretq_u16_s16(mn[1]));
        auto m = vcombine_u8(m0, m1);
        auto c = vcombine_u8(vmovn_u16(vreinterpretq_u16_s16(sc[0])), vmovn_u16(vreinterpretq_u16_s16(sc[1])));
        vst1q_u8(p, vsliq_n_u8(c, vshrq_n_u8(m, 4), 6));
        vst1_u8(p + 16, vsli_n_u8(m0, m1, 4));
    }
}
// One activation row. As in ggml_gemv_q4_K_8x8_q8_K, n is a multiple
// of QK_K and cols is a multiple of 8. Preserve the original FMA order.
static inline void multiply(int n, float *dst, const void *vx, const void *vy, int cols) {
    const auto *w = static_cast<const block_q4_Kx8 *>(vx);
    const auto *a = static_cast<const block_q8_K *>(vy);
    const int blocks = n / QK_K;
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            const auto &y = a[b];
            float32x4_t factor[2], offset[2];
            int32x4_t bias[2] = {};
            auto sums = y.d == 0.f ? vdupq_n_s16(0) : vpaddq_s16(vld1q_s16(y.bsums), vld1q_s16(y.bsums + 8));
            for (int g = 0; g < 2; ++g) {
                const auto d = vreinterpret_f16_u16(vld1_u16(w->d + 4 * g));
                const auto m = vreinterpret_f16_u16(vld1_u16(w->dmin + 4 * g));
                factor[g] = vmulq_n_f32(vcvt_f32_f16(d), y.d);
                offset[g] = vmulq_n_f32(vcvt_f32_f16(m), y.d);
            }
#pragma clang loop unroll(full)
            for (int s = 0; s < 4; ++s) {
                int16x8_t sc[2], mn[2];
                int32x4_t dots[2][2] = {};
                auto consume = [&](const int i, const auto k) __attribute__((always_inline)) {
                    const auto lo = vld1q_s8(y.qs + 64 * s + (i / 4) * 16);
                    const auto hi = vld1q_s8(y.qs + 64 * s + (i / 4) * 16 + 32);
                    for (int j = 0; j < 2; ++j) {
                        const auto q = vld1q_u8(w->qs + 256 * s + 32 * i + 16 * j);
                        dots[0][j] = vdotq_laneq_s32(dots[0][j], vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))), lo,
                                                     decltype(k)::value);
                        dots[1][j] =
                            vdotq_laneq_s32(dots[1][j], vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), hi, decltype(k)::value);
                    }
                };
                for (int i = 0; i < 8; i += 4) {
                    consume(i, std::integral_constant<int, 0>{});
                    consume(i + 1, std::integral_constant<int, 1>{});
                    consume(i + 2, std::integral_constant<int, 2>{});
                    consume(i + 3, std::integral_constant<int, 3>{});
                }
                unpack(w->scales + 24 * s, sc, mn);
                for (int half = 0; half < 2; ++half) {
                    for (int g = 0; g < 2; ++g) {
                        const auto d = dots[half][g];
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
            for (int g = 0; g < 2; ++g) out[g] = vmlsq_f32(out[g], vcvtq_f32_s32(bias[g]), offset[g]);
        }
        for (int g = 0; g < 2; ++g) vst1q_f32(dst + col + 4 * g, out[g]);
    }
}

// Restore an 8-byte interleave vector for the prompt GEMM kernel.
static inline uint8x16_t native_q(const uint8_t *p, int j) {
    const auto a = vreinterpretq_u32_u8(vld1q_u8(p + 16 * (j / 2)));
    const auto b = vreinterpretq_u32_u8(vld1q_u8(p + 16 * (j / 2) + 32));
    return vreinterpretq_u8_u32((j & 1) ? vzip2q_u32(a, b) : vzip1q_u32(a, b));
}

// For prompt GEMM keep the original interleaved Q8_K activations, exact
// target kernel and rounding. Restore one eight-column tile at a time.
static inline void restore(block_q4_Kx8 &w, const block_q4_Kx8 &src) {
    memcpy(w.d, src.d, sizeof w.d);
    memcpy(w.dmin, src.dmin, sizeof w.dmin);
    for (int s = 0; s < 4; ++s) {
        int16x8_t sc[2], mn[2];
        unpack(src.scales + s * 24, sc, mn);
        for (int r = 0; r < 2; ++r) {
            auto *p = w.scales + s * 24 + r * 12;
            const auto a = vmovn_u16(vreinterpretq_u16_s16(sc[r]));
            const auto b = vmovn_u16(vreinterpretq_u16_s16(mn[r]));
            const auto sm = vzip_u32(vreinterpret_u32_u8(a), vreinterpret_u32_u8(b));
            vst1_u8(p, vsli_n_u8(vreinterpret_u8_u32(sm.val[0]), vshr_n_u8(vreinterpret_u8_u32(sm.val[1]), 4), 6));
            const auto tails = vget_lane_u32(vreinterpret_u32_u8(vsli_n_u8(a, b, 4)), 1);
            memcpy(p + 8, &tails, sizeof tails);
        }
    }
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 4; ++j) vst1q_u8(w.qs + 64 * i + 16 * j, native_q(src.qs + 64 * i, j));
}

static inline void gemm(float *dst, size_t stride, const void *vx, const void *vy, int rows, int cols) {
    alignas(64) block_q4_Kx8 tile[8];
    const auto *w = static_cast<const block_q4_Kx8 *>(vx);
    for (int col = 0; col < cols; col += 8, w += 8) {
        for (int b = 0; b < 8; ++b) restore(tile[b], w[b]);
        ggml_gemm_q4_K_8x8_q8_K(2048, dst + col, stride, tile, vy, rows, 8);
    }
}
} // namespace qwen_lane
