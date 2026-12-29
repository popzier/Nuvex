#pragma once
// Include after PackedQ5.h. Inputs are the n/256 blocks prepared by
// qwen_packed5::prepare<2>(..., rows=3) with row 2 duplicated.
// Output width is a multiple of eight. No fourth row is accessed.
#include <cstring>
namespace qwen_third5 {
// Convert each set of four FP16 scales before expanding the I8MM pairs.
// Keep this helper local so both Team/MultiQ4.h and Depth/MultiQ4.h work.
static inline float32x4_t weight_scale(const uint16_t *p, int g) {
    const auto v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p + 4 * (g / 2))));
    return (g & 1) ? vzip2q_f32(v, v) : vzip1q_f32(v, v);
}

static inline void execute(int n, float *dst, size_t stride, const void *vx, const qwen_packed5::Packed<2> *packed,
                           int cols) {
    const auto *w = static_cast<const block_q5_Kx8 *>(vx);
    const int blocks = n / QK_K;
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[4] = {};
        float32x4_t third[2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            const auto &y = packed[b];
            float32x4_t factor[4], offset[4], f3[2], m3[2];
            for (int i = 0; i < 2; ++i) {
                f3[i] = vmulq_f32(y.d[1], vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w->d + 4 * i))));
                m3[i] = vmulq_f32(y.d[1], vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w->dmin + 4 * i))));
            }
            for (int g = 0; g < 4; ++g) {
                factor[g] = vmulq_f32(weight_scale(w->d, g), y.d[0]);
                offset[g] = vmulq_f32(weight_scale(w->dmin, g), y.d[0]);
            }
            // LD3 splits four 12-byte records into scale, minimum and tail.
            // Reassemble both halves in groups of four output columns.
            uint8x16_t scales[4], mins[4];
            for (int k = 0; k < 2; ++k) {
                uint32_t wordbuf[12];
                std::memcpy(wordbuf, w->scales + 48 * k, sizeof wordbuf);
                const auto words = vld3q_u32(wordbuf);
                const auto l = vreinterpretq_u8_u32(words.val[0]);
                const auto m = vreinterpretq_u8_u32(words.val[1]);
                const auto t = vreinterpretq_u8_u32(words.val[2]);
                const auto sl = vandq_u8(l, vdupq_n_u8(63)), ml = vandq_u8(m, vdupq_n_u8(63));
                const auto sh = vsriq_n_u8(vshrq_n_u8(l, 2), vshlq_n_u8(t, 4), 4);
                const auto mh = vsriq_n_u8(vshrq_n_u8(m, 2), t, 4);
                scales[2 * k] =
                    vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(sl), vreinterpretq_u64_u8(sh)));
                scales[2 * k + 1] =
                    vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(sl), vreinterpretq_u64_u8(sh)));
                mins[2 * k] = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(ml), vreinterpretq_u64_u8(mh)));
                mins[2 * k + 1] =
                    vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(ml), vreinterpretq_u64_u8(mh)));
            }
            for (int s = 0; s < 4; ++s) {
                const auto sc = scales[s], mn = mins[s];
                const auto *qh = w->qh;
                // Keep the high-bit-plane loads inside this loop.
                asm volatile("" : "+r"(qh));
                const auto shift = vdupq_n_s8(-2 * s);
                int32x4_t dots[2][4][2] = {};
                for (int i = 0; i < 4; ++i) {
                    for (int g = 0; g < 4; ++g) {
                        const int k = 64 * i + 16 * g;
                        const auto q = vld1q_u8(w->qs + 256 * s + k);
                        auto h = vshlq_u8(vld1q_u8(qh + k), shift);
                        auto qlo = vsliq_n_u8(q, vandq_u8(h, vdupq_n_u8(1)), 4);
                        auto qhi = vsriq_n_u8(vshlq_n_u8(vandq_u8(h, vdupq_n_u8(2)), 3), q, 4);
                        dots[0][g][0] = vmmlaq_s32(dots[0][g][0], vreinterpretq_s8_u8(qlo), y.q[8 * s + i][0]);
                        dots[1][g][0] = vmmlaq_s32(dots[1][g][0], vreinterpretq_s8_u8(qhi), y.q[8 * s + i + 4][0]);
                        dots[0][g][1] = vdotq_s32(dots[0][g][1], vreinterpretq_s8_u8(qlo), y.q[8 * s + i][1]);
                        dots[1][g][1] = vdotq_s32(dots[1][g][1], vreinterpretq_s8_u8(qhi), y.q[8 * s + i + 4][1]);
                    }
                }
                for (int g = 0; g < 4; ++g) {
                    // The decoded vectors store columns 0..3 for both halves,
                    // then columns 4..7 for both halves. TBL zero-pads
                    // the expanded 32-bit scales and 16-bit minima.
                    const int start = 8 * (g / 2) + 2 * (g % 2);
                    const uint8x16_t si = {0, 127, 127, 127, 0, 127, 127, 127, 1, 127, 127, 127, 1, 127, 127, 127};
                    for (int h = 0; h < 2; ++h) {
                        const auto scale =
                            vreinterpretq_s32_u8(vqtbl1q_u8(sc, vaddq_u8(si, vdupq_n_u8(start + 4 * h))));
                        auto v = vcvtq_f32_s32(vmulq_s32(scale, dots[h][g][0]));
                        out[g] = vfmaq_f32(out[g], factor[g], v);
                    }
                    const uint8x16_t mi = {0, 127, 0, 127, 1, 127, 1, 127, 4, 127, 4, 127, 5, 127, 5, 127};
                    const auto m = vreinterpretq_s16_u8(vqtbl1q_u8(mn, vaddq_u8(mi, vdupq_n_u8(start))));
                    const auto sum = y.sums[s][0];
                    auto bias = vmull_s16(vget_low_s16(m), vget_low_s16(sum));
                    bias = vmlal_high_s16(bias, m, sum);
                    out[g] = vmlsq_f32(out[g], offset[g], vcvtq_f32_s32(bias));
                }
                // For an unpaired input each SDOT lane covers four bytes.
                // Pairwise addition completes the same eight-byte dot as I8MM.
                // Apply low FMA, high FMA and bias in b13721 order.
                const auto sum = y.sums[s][1];
                for (int g = 0; g < 2; ++g) {
                    for (int h = 0; h < 2; ++h) {
                        const uint8x16_t idx = {0, 127, 127, 127, 1, 127, 127, 127,
                                                2, 127, 127, 127, 3, 127, 127, 127};
                        const auto sc3 =
                            vreinterpretq_s32_u8(vqtbl1q_u8(sc, vaddq_u8(idx, vdupq_n_u8(8 * g + 4 * h))));
                        const auto dot = vpaddq_s32(dots[h][2 * g][1], dots[h][2 * g + 1][1]);
                        third[g] = vfmaq_f32(third[g], f3[g], vcvtq_f32_s32(vmulq_s32(dot, sc3)));
                    }
                    const auto m = vreinterpretq_s16_u16(vmovl_u8(g ? vget_high_u8(mn) : vget_low_u8(mn)));
                    auto bias = vmull_laneq_s16(vget_low_s16(m), sum, 0);
                    bias = vmlal_high_laneq_s16(bias, m, sum, 4);
                    third[g] = vmlsq_f32(third[g], m3[g], vcvtq_f32_s32(bias));
                }
            }
        }
        for (int g = 0; g < 2; ++g) {
            const auto z = vuzpq_f32(out[2 * g], out[2 * g + 1]);
            vst1q_f32(dst + col + 4 * g, z.val[0]);

            vst1q_f32(dst + stride + col + 4 * g, z.val[1]);

            vst1q_f32(dst + 2 * stride + col + 4 * g, third[g]);
        }
    }
}

} // namespace qwen_third5
