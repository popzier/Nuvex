#pragma once
// Two contiguous Q8_K rows times the native Q4_Kx8 repack on AArch64 I8MM.
// Preserve b13721's per-32-element FMA order and per-256-element correction.
#include "SingleQ4.h"

namespace qwen_pair {
struct Activation {
    int8x16_t q[32]; // Each vector holds the same 8 features of both rows.
    int16x8_t sums[2];
    float d[2];
};

static inline int16x8_t sums(const block_q8_K & y) {
    // GGML may leave bsums uninitialized for a zero block.
    return y.d == 0.0f ? vdupq_n_s16(0)
                       : vpaddq_s16(vld1q_s16(y.bsums), vld1q_s16(y.bsums + 8));
}

template <bool pack>
static inline void compute(int blocks, float * dst, size_t stride, const block_q4_Kx8 * w,
                           const block_q8_K * a, int cols) {
    // Qwen4's 2048-wide projections have eight blocks. Interleave the two
    // input rows once per chunk, reusing 4480 bytes of scratch across columns.
    Activation prepared[pack ? 8 : 1];
    if constexpr (pack) {
        for (int b = 0; b < blocks; ++b) {
            const auto & y0 = a[b], & y1 = a[b + blocks];
            for (int i = 0; i < 32; i += 2) {
                const auto p = vreinterpretq_s64_s8(vld1q_s8(y0.qs + i*8));
                const auto q = vreinterpretq_s64_s8(vld1q_s8(y1.qs + i*8));
                prepared[b].q[i]   = vreinterpretq_s8_s64(vzip1q_s64(p, q));
                prepared[b].q[i+1] = vreinterpretq_s8_s64(vzip2q_s64(p, q));
            }
            for (int r = 0; r < 2; ++r) {
                const auto & y = a[b + r*blocks];
                prepared[b].sums[r] = sums(y);
                prepared[b].d[r] = y.d;
            }
        }
    }
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[2][2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            float32x4_t factor[2][2];
            int32x4_t bias[2][2] = {};
            int16x8_t sum[2];
            for (int r = 0; r < 2; ++r) {
                const auto & y = a[b + r*blocks];
                sum[r] = pack ? prepared[b].sums[r] : sums(y);
                const float d = pack ? prepared[b].d[r] : y.d;
                for (int g = 0; g < 2; ++g) {
                    const auto scale = vreinterpret_f16_u16(vld1_u16(w->d + 4*g));
                    factor[r][g] = vmulq_n_f32(vcvt_f32_f16(scale), d);
                }
            }
            for (int s = 0; s < 4; ++s) {
                int32x4_t dots[2][4] = {};
                for (int i = 0; i < 4; ++i) {
                    const int base = 8*s + i;
                    const auto lo = pack ? prepared[b].q[base]
                        : vcombine_s8(vld1_s8(a[b].qs + 8*base), vld1_s8(a[b + blocks].qs + 8*base));
                    const auto hi = pack ? prepared[b].q[base+4]
                        : vcombine_s8(vld1_s8(a[b].qs + 8*base + 32), vld1_s8(a[b + blocks].qs + 8*base + 32));
                    for (int j = 0; j < 4; ++j) {
                        const auto q = vld1q_u8(w->qs + 256*s + 64*i + 16*j);
                        dots[0][j] = vmmlaq_s32(dots[0][j], vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))), lo);
                        dots[1][j] = vmmlaq_s32(dots[1][j], vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), hi);
                    }
                }
                int16x8_t sc[2], mn[2];
                qwen_single::unpack(w->scales + 24*s, sc, mn);
                for (int half = 0; half < 2; ++half) {
                    for (int g = 0; g < 2; ++g) {
                        const auto dot = vuzpq_s32(dots[half][2*g], dots[half][2*g+1]);
                        const auto scale = vmovl_s16(g ? vget_high_s16(sc[half]) : vget_low_s16(sc[half]));
                        for (int r = 0; r < 2; ++r) {
                            const auto value = vcvtq_f32_s32(vmulq_s32(scale, dot.val[r]));
                            out[r][g] = vfmaq_f32(out[r][g], factor[r][g], value);
                        }
                    }
                }
                for (int r = 0; r < 2; ++r) {
                    bias[r][0] = vmlal_laneq_s16(bias[r][0], vget_low_s16(mn[0]), sum[r], 0);
                    bias[r][1] = vmlal_high_laneq_s16(bias[r][1], mn[0], sum[r], 0);
                    bias[r][0] = vmlal_laneq_s16(bias[r][0], vget_low_s16(mn[1]), sum[r], 1);
                    bias[r][1] = vmlal_high_laneq_s16(bias[r][1], mn[1], sum[r], 1);
                    sum[r] = vextq_s16(sum[r], sum[r], 2);
                }
            }
            for (int r = 0; r < 2; ++r) {
                const float d = pack ? prepared[b].d[r] : a[b + r*blocks].d;
                for (int g = 0; g < 2; ++g) {
                    const auto m = vreinterpret_f16_u16(vld1_u16(w->dmin + 4*g));
                    const auto offset = vmulq_n_f32(vcvt_f32_f16(m), d);
                    out[r][g] = vmlsq_f32(out[r][g], vcvtq_f32_s32(bias[r][g]), offset);
                }
            }
        }
        for (int r = 0; r < 2; ++r)
            for (int g = 0; g < 2; ++g)
                vst1q_f32(dst + r*stride + col + 4*g, out[r][g]);
    }
}

static inline void compute_packed(int blocks, float * dst, size_t stride, const block_q4_Kx8 * w,
                           const block_q8_K * a, int cols) {
    // Qwen4's 2048-wide projections have eight blocks. Interleave the two
    // input rows once per chunk, reusing 4480 bytes of scratch across columns.
    struct Pair {
        int8x16_t q[32];
        int8x16_t high, low;
        float d[2];
    } prepared[8];
    {
        for (int b = 0; b < blocks; ++b) {
            const auto & y0 = a[b], & y1 = a[b + blocks];
            for (int i = 0; i < 32; i += 2) {
                const auto p = vreinterpretq_s64_s8(vld1q_s8(y0.qs + i*8));
                const auto q = vreinterpretq_s64_s8(vld1q_s8(y1.qs + i*8));
                prepared[b].q[i]   = vreinterpretq_s8_s64(vzip1q_s64(p, q));
                prepared[b].q[i+1] = vreinterpretq_s8_s64(vzip2q_s64(p, q));
            }
            const auto s0 = sums(y0), s1 = sums(y1);
            // For each sum s in [-4096,4064], signed low = s modulo 256
            // in [-128,127], high = floor((s+128)/256). Thus s is
            // exactly high*256 + low, including negative half-way ties.
            prepared[b].low = vcombine_s8(vmovn_s16(s0), vmovn_s16(s1));
            prepared[b].high = vcombine_s8(vrshrn_n_s16(s0, 8), vrshrn_n_s16(s1, 8));
            prepared[b].d[0] = y0.d;
            prepared[b].d[1] = y1.d;
        }
    }
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[4] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            // Keep the I8MM lane order [col0/row0, col0/row1,
            // col1/row0, col1/row1] through the final correction.
            const float32x2_t d = vld1_f32(prepared[b].d);
            const auto paired = vcombine_f32(d, d);
            float32x4_t factor[4];
            const auto wv = vreinterpretq_f16_u16(vld1q_u16(w->d));
            const auto wl = vzip1q_f16(wv, wv), wh = vzip2q_f16(wv, wv);
            for (int g = 0; g < 2; ++g) {
                const auto wq = g ? wh : wl;
                factor[2*g] = vmulq_f32(vcvt_f32_f16(vget_low_f16(wq)), paired);
                factor[2*g+1] = vmulq_f32(vcvt_f32_f16(vget_high_f16(wq)), paired);
            }
            uint8x16x4_t mins;
            for (int s = 0; s < 4; ++s) {
                int32x4_t dots[2][4] = {};
                for (int i = 0; i < 4; ++i) {
                    const int base = 8*s + i;
                    const auto lo = prepared[b].q[base];
                    const auto hi = prepared[b].q[base+4];
                    for (int j = 0; j < 4; ++j) {
                        const auto q = vld1q_u8(w->qs + 256*s + 64*i + 16*j);
                        dots[0][j] = vmmlaq_s32(dots[0][j], vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))), lo);
                        dots[1][j] = vmmlaq_s32(dots[1][j], vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), hi);
                    }
                }
                // As in qwen_single::unpack, but keep the two records in
                // byte form for the lookup and the 8x8 correction below.
                const auto p = w->scales + 24*s;
                const auto low = vcombine_u8(vld1_u8(p), vld1_u8(p + 12));
                const uint8x16_t idx = {0,1,2,3,0,1,2,3,12,13,14,15,12,13,14,15};
                const auto tail = vqtbl1q_u8(vld1q_u8(p + 8), idx);
                const int8x16_t shift = {4,4,4,4,0,0,0,0,4,4,4,4,0,0,0,0};
                const auto upper = vshlq_u8(tail, shift);
                const auto hi = vreinterpretq_u32_u8(vsriq_n_u8(vshrq_n_u8(low, 2), upper, 4));
                const auto lo = vreinterpretq_u32_u8(vandq_u8(low, vdupq_n_u8(63)));
                mins.val[s] = vreinterpretq_u8_u32(vuzp2q_u32(lo, hi));
                const auto raw = vreinterpretq_u8_u32(vuzp1q_u32(lo, hi));
                for (int half = 0; half < 2; ++half) {
                    // Table lookup widens and duplicates a pair of scales.
                    for (int g = 0; g < 4; ++g) {
                        const uint8x16_t sm = {0,127,127,127,0,127,127,127,1,127,127,127,1,127,127,127};
                        const auto sel = vaddq_u8(sm, vdupq_n_u8(8*(g/2)+4*half+2*(g%2)));
                        const auto scale = vreinterpretq_s32_u8(vqtbl1q_u8(raw, sel));
                        const auto value = vcvtq_f32_s32(vmulq_s32(scale, dots[half][g]));
                        out[g] = vfmaq_f32(out[g], factor[g], value);
                    }
                }
            }
            // Gather two columns of eight unsigned six-bit minima per
            // vector. I8MM computes both activation rows in one pass.
            int32x4_t bias[4];
            for (int g = 0; g < 4; ++g) {
                const uint8x16_t idx = {0,4,16,20,32,36,48,52,1,5,17,21,33,37,49,53};
                const auto selector = vaddq_u8(idx, vdupq_n_u8(8*(g/2)+2*(g%2)));
                const auto m = vreinterpretq_s8_u8(vqtbl4q_u8(mins, selector));
                const auto hi = vmmlaq_s32(vdupq_n_s32(0), m, prepared[b].high);
                bias[g] = vmmlaq_s32(vshlq_n_s32(hi, 8), m, prepared[b].low);
            }
            const auto mv = vreinterpretq_f16_u16(vld1q_u16(w->dmin));
            const auto ml = vzip1q_f16(mv, mv), mh = vzip2q_f16(mv, mv);
            for (int g = 0; g < 2; ++g) {
                const auto m = g ? mh : ml;
                const auto ofs0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(m)), paired);
                const auto ofs1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(m)), paired);
                out[2*g] = vmlsq_f32(out[2*g], vcvtq_f32_s32(bias[2*g]), ofs0);
                out[2*g+1] = vmlsq_f32(out[2*g+1], vcvtq_f32_s32(bias[2*g+1]), ofs1);
            }
        }
        for (int g = 0; g < 2; ++g) {
            vst1q_f32(dst + col + 4*g, vuzp1q_f32(out[2*g], out[2*g+1]));
            vst1q_f32(dst + stride + col + 4*g, vuzp2q_f32(out[2*g], out[2*g+1]));
        }
    }
}

#if defined(QWEN_SIM_LANE)
// Direct two-row SDOT on four-byte groups, sharing the unpacked Q4 nibbles.
static inline void multiply_lane(float *dst, size_t stride, const void *vx, const void *vy, int cols) {
    constexpr int blocks = 8;
    const auto *w = static_cast<const block_q4_Kx8 *>(vx);
    const auto *a = static_cast<const block_q8_K *>(vy);
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[2][2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            float32x4_t factor[2][2];
            int32x4_t bias[2][2] = {};
            int16x8_t sum[2];
            for (int r = 0; r < 2; ++r) {
                const auto &y = a[b + r * blocks];
                sum[r] = sums(y);
                const float d = y.d;
                for (int g = 0; g < 2; ++g) {
                    const auto scale = vreinterpret_f16_u16(vld1_u16(w->d + 4 * g));
                    factor[r][g] = vmulq_n_f32(vcvt_f32_f16(scale), d);
                }
            }
#pragma clang loop unroll(full)
            for (int s = 0; s < 4; s++) {
                int32x4_t dots[2][2][2] = {};
                int16x8_t sc[2], mn[2];
                auto consume = [&](int i, auto k) __attribute__((always_inline)) {
                    for (int g = 0; g < 2; ++g) {
                        const auto q = vld1q_u8(w->qs + 256 * s + 32 * i + 16 * g);
                        for (int r = 0; r < 2; ++r) {
                            const auto *p = a[b + r * blocks].qs + 64 * s + (i / 4) * 16;
                            dots[0][g][r] =
                                vdotq_laneq_s32(dots[0][g][r], vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))),
                                                vld1q_s8(p), decltype(k)::value);
                            dots[1][g][r] = vdotq_laneq_s32(dots[1][g][r], vreinterpretq_s8_u8(vshrq_n_u8(q, 4)),
                                                            vld1q_s8(p + 32), decltype(k)::value);
                        }
                    }
                };
                for (int i = 0; i < 8; i += 4) {
                    consume(i, std::integral_constant<int, 0>{});
                    consume(i + 1, std::integral_constant<int, 1>{});
                    consume(i + 2, std::integral_constant<int, 2>{});
                    consume(i + 3, std::integral_constant<int, 3>{});
                }
                qwen_lane::unpack(w->scales + 24 * s, sc, mn);
                for (int half = 0; half < 2; half++)
                    for (int g = 0; g < 2; g++) {
                        const auto scale = vmovl_s16(g ? vget_high_s16(sc[half]) : vget_low_s16(sc[half]));
                        for (int r = 0; r < 2; ++r) {
                            const auto value = vcvtq_f32_s32(vmulq_s32(scale, dots[half][g][r]));
                            out[r][g] = vfmaq_f32(out[r][g], factor[r][g], value);
                        }
                    }
                for (int r = 0; r < 2; ++r) {
                    bias[r][0] = vmlal_laneq_s16(bias[r][0], vget_low_s16(mn[0]), sum[r], 0);
                    bias[r][1] = vmlal_high_laneq_s16(bias[r][1], mn[0], sum[r], 0);
                    bias[r][0] = vmlal_laneq_s16(bias[r][0], vget_low_s16(mn[1]), sum[r], 1);
                    bias[r][1] = vmlal_high_laneq_s16(bias[r][1], mn[1], sum[r], 1);
                    sum[r] = vextq_s16(sum[r], sum[r], 2);
                }
            }
            for (int r = 0; r < 2; ++r) {
                const float d = a[b + r * blocks].d;
                for (int g = 0; g < 2; ++g) {
                    const auto m = vreinterpret_f16_u16(vld1_u16(w->dmin + 4 * g));
                    const auto offset = vmulq_n_f32(vcvt_f32_f16(m), d);
                    out[r][g] = vmlsq_f32(out[r][g], vcvtq_f32_s32(bias[r][g]), offset);
                }
            }
        }
        for (int r = 0; r < 2; ++r)
            for (int g = 0; g < 2; ++g)
                vst1q_f32(dst + r * stride + col + 4 * g, out[r][g]);
    }
}
#endif

// Each chunk has a multiple of 8 columns. The output stride counts floats.
static inline void multiply(int n, float * dst, size_t stride, const void * vx, const void * vy, int cols) {
#if defined(QWEN_SIM_LANE)
    if (n == 2048) return multiply_lane(dst, stride, vx, vy, cols);
#endif
    const auto * w = static_cast<const block_q4_Kx8 *>(vx);
    const auto * a = static_cast<const block_q8_K *>(vy);
    const int blocks = n / QK_K;
    if (blocks <= 8 && cols >= 64) {
#if defined(QWEN_PAIR_LEGACY)
        compute<true>(blocks, dst, stride, w, a, cols);
#else
        compute_packed(blocks, dst, stride, w, a, cols);
#endif
    } else {
        compute<false>(blocks, dst, stride, w, a, cols);
    }
}
}
