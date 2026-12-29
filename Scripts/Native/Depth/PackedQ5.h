#pragma once
// Keep I8MM's paired activation lanes all the way through the last
// sub-block. Each pair shares the same Q5_K scale lookup and fifth-bit
// expansion. Q5_K subtracts its offset after every 64 values, unlike Q4_K.
#include "MultiQ4.h"
#include "MultiQ5.h"

namespace qwen_packed5 {
template <int P> struct Packed {
    int8x16_t q[32][P];
    int16x8_t sums[4][P];
    float32x4_t d[P];
};

template <int P> static inline void prepare(Packed<P> &input, const block_q8_K *a, int blocks, int rows) {
    for (int p = 0; p < P; ++p) {
        const auto &l = a[(2 * p) * blocks];
        const auto &h = a[(2 * p + 1 < rows ? 2 * p + 1 : 2 * p) * blocks];
        const float32x2_t d = {l.d, h.d};
        input.d[p] = vcombine_f32(d, d);
        // The bias dot needs [sum(L,lo),sum(H,lo)] twice, followed by
        // [sum(L,hi),sum(H,hi)] twice, for a pair of output channels.
        const auto s0 = qwen_pair::sums(l);
        const auto s1 = qwen_pair::sums(h);
        for (int i = 0; i < 2; ++i) {
            auto v = vreinterpretq_s32_s16(i ? vzip2q_s16(s0, s1) : vzip1q_s16(s0, s1));
            auto dup = vzipq_s32(v, v);
            input.sums[i * 2][p] = vreinterpretq_s16_s32(dup.val[0]);
            input.sums[i * 2 + 1][p] = vreinterpretq_s16_s32(dup.val[1]);
        }
        for (int i = 0; i < 32; i += 2) {
            const auto v = vreinterpretq_s64_s8(vld1q_s8(l.qs + 8 * i));
            const auto u = vreinterpretq_s64_s8(vld1q_s8(h.qs + 8 * i));
            input.q[i][p] = vreinterpretq_s8_s64(vzip1q_s64(v, u));
            input.q[i + 1][p] = vreinterpretq_s8_s64(vzip2q_s64(v, u));
        }
    }
}

template <int P>
static inline void kernel(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols, int rows) {
    const auto *w = static_cast<const block_q5_Kx8 *>(vx);
    const auto *a = static_cast<const block_q8_K *>(vy);
    const int blocks = n / QK_K;
    static_assert(P == 1 || P == 2);
    Packed<P> packed[32];
    for (int b = 0; b < blocks; ++b)
        prepare(packed[b], a + b, blocks, rows);
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[4][P] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            const auto &y = packed[b];
            float32x4_t factor[4][P], offset[4][P];
            for (int g = 0; g < 4; ++g) {
                for (int p = 0; p < P; ++p) {
                    factor[g][p] = vmulq_f32(qwen_multi4::duplicate_scale(w->d, g), y.d[p]);
                    offset[g][p] = vmulq_f32(qwen_multi4::duplicate_scale(w->dmin, g), y.d[p]);
                }
            }
            for (int s = 0; s < 4; ++s) {
                uint8x16_t mn;
                const auto sc = qwen_multi4::metadata(w->scales + 24 * s, mn);
                const auto *qh = w->qh;
                // Keep the high-bit-plane loads inside this loop.
                asm volatile("" : "+r"(qh));
                const auto shift = vdupq_n_s8(-2 * s);
                int32x4_t dots[2][4][P] = {};
                for (int i = 0; i < 4; ++i) {
                    for (int g = 0; g < 4; ++g) {
                        const int k = 64 * i + 16 * g;
                        const auto q = vld1q_u8(w->qs + 256 * s + k);
                        auto h = vshlq_u8(vld1q_u8(qh + k), shift);
                        auto qlo = vsliq_n_u8(q, vandq_u8(h, vdupq_n_u8(1)), 4);
                        auto qhi = vsriq_n_u8(vshlq_n_u8(vandq_u8(h, vdupq_n_u8(2)), 3), q, 4);
                        for (int p = 0; p < P; ++p) {
                            dots[0][g][p] = vmmlaq_s32(dots[0][g][p], vreinterpretq_s8_u8(qlo), y.q[8 * s + i][p]);
                            dots[1][g][p] = vmmlaq_s32(dots[1][g][p], vreinterpretq_s8_u8(qhi), y.q[8 * s + i + 4][p]);
                        }
                    }
                }
                for (int g = 0; g < 4; ++g) {
                    // metadata() stores columns 0..3 for both halves,
                    // then columns 4..7 for both halves. TBL zero-pads
                    // the expanded 32-bit scales and 16-bit minima.
                    const int start = 8 * (g / 2) + 2 * (g % 2);
                    const uint8x16_t si = {0, 127, 127, 127, 0, 127, 127, 127, 1, 127, 127, 127, 1, 127, 127, 127};
                    for (int h = 0; h < 2; ++h) {
                        const auto scale =
                            vreinterpretq_s32_u8(vqtbl1q_u8(sc, vaddq_u8(si, vdupq_n_u8(start + 4 * h))));
                        for (int p = 0; p < P; ++p) {
                            auto v = vcvtq_f32_s32(vmulq_s32(scale, dots[h][g][p]));
                            out[g][p] = vfmaq_f32(out[g][p], factor[g][p], v);
                        }
                    }
                    const uint8x16_t mi = {0, 127, 0, 127, 1, 127, 1, 127, 4, 127, 4, 127, 5, 127, 5, 127};
                    const auto m = vreinterpretq_s16_u8(vqtbl1q_u8(mn, vaddq_u8(mi, vdupq_n_u8(start))));
                    for (int p = 0; p < P; ++p) {
                        const auto sum = y.sums[s][p];
                        auto bias = vmull_s16(vget_low_s16(m), vget_low_s16(sum));
                        bias = vmlal_high_s16(bias, m, sum);
                        out[g][p] = vmlsq_f32(out[g][p], offset[g][p], vcvtq_f32_s32(bias));
                    }
                }
            }
        }
        for (int g = 0; g < 2; ++g) {
            for (int p = 0; p < P; ++p) {
                const auto z = vuzpq_f32(out[2 * g][p], out[2 * g + 1][p]);
                vst1q_f32(dst + 2 * p * stride + col + 4 * g, z.val[0]);
                if (2 * p + 1 < rows)
                    vst1q_f32(dst + (2 * p + 1) * stride + col + 4 * g, z.val[1]);
            }
        }
    }
}
// The caller provides 2, 3 or 4 contiguous Q8_K rows, n divisible by
// 256 and cols divisible by 8. A three-row batch repeats only the final
// input in a dummy lane and never stores a fourth result.
static inline void multiply(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols, int rows) {
    if (n > 32 * QK_K) {
        if (rows == 2)
            qwen_pair5::multiply(n, dst, stride, vx, vy, cols);
        else
            qwen_multi5::multiply(n, dst, stride, vx, vy, cols, rows);
        return;
    }
    if (rows == 2)
        kernel<1>(n, dst, stride, vx, vy, cols, rows);
    else
        kernel<2>(n, dst, stride, vx, vy, cols, rows);
}
static inline void pair(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols) {
    multiply(n, dst, stride, vx, vy, cols, 2);
}
} // namespace qwen_packed5
