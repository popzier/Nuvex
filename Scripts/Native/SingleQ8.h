#pragma once
#include <arm_neon.h>

// arm64 simulator, b13721 q8_0_4x8 only. Keep each 32-element block's
// integer dot, scale multiplication and serial FMA exactly as in b13721.
// The long projections stream one packed group at a time. For short
// projections reuse each loaded activation across two packed groups.
namespace qwen_single8 {
template <int Groups>
static inline void group(int nb, float *__restrict s, const block_q8_0x4 *__restrict w,
                         const block_q8_0 *__restrict x) {
    float32x4_t sums[Groups] = {};
    for (int j = 0; j < nb; ++j) {
        const int64x2_t lo = vreinterpretq_s64_s8(vld1q_s8(x[j].qs));
        const int64x2_t hi = vreinterpretq_s64_s8(vld1q_s8(x[j].qs + 16));
        const int8x16_t a[4] = {
            vreinterpretq_s8_s64(vdupq_laneq_s64(lo, 0)), vreinterpretq_s8_s64(vdupq_laneq_s64(lo, 1)),
            vreinterpretq_s8_s64(vdupq_laneq_s64(hi, 0)), vreinterpretq_s8_s64(vdupq_laneq_s64(hi, 1))};
        const float32x4_t ad = vcvt_f32_f16(vreinterpret_f16_u16(vld1_dup_u16(&x[j].d)));
#pragma clang loop unroll(full)
        for (int k = 0; k < Groups; ++k) {
            const auto &b = w[k * nb + j];
            int32x4_t u = {}, v = {};
            // Independent loads let Clang form LDP pairs and schedule the
            // dots without requiring four adjacent SIMD registers for LD1.
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                u = vdotq_s32(u, vld1q_s8(b.qs + r * 32), a[r]);
                v = vdotq_s32(v, vld1q_s8(b.qs + r * 32 + 16), a[r]);
            }
            const float32x4_t bd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b.d)));
            sums[k] = vfmaq_f32(sums[k], vcvtq_f32_s32(vpaddq_s32(u, v)), vmulq_f32(ad, bd));
        }
    }
    for (int k = 0; k < Groups; ++k) vst1q_f32(s + k * 4, sums[k]);
}

static inline void multiply(int n, float *__restrict s, const void *__restrict vx, const void *__restrict vy, int nc) {
    const int nb = n / QK8_0;
    const auto *w = static_cast<const block_q8_0x4 *>(vx);
    const auto *x = static_cast<const block_q8_0 *>(vy);
    if (n <= 2048) {
        for (; nc >= 8; nc -= 8, s += 8, w += 2 * nb) group<2>(nb, s, w, x);
    }
    for (; nc >= 4; nc -= 4, s += 4, w += nb) group<1>(nb, s, w, x);
}
} // namespace qwen_single8
