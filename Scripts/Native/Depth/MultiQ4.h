#pragma once
// Three or four independent contiguous Q8_K rows times the standard
// Q4_Kx8 repack. Include after repack.h on AArch64 with I8MM + DotProd.
#include "PairQ4.h"

namespace qwen_multi4 {
struct Input {
    int8x16_t q[32][2];
    int8x16_t high[2], low[2];
    float d[2][2];
};

static inline void prepare(Input & t, int r, const block_q8_K & y0, const block_q8_K & y1) {
    for (int i = 0; i < 32; i += 2) {
        const auto p = vreinterpretq_s64_s8(vld1q_s8(y0.qs + i*8));
        const auto q = vreinterpretq_s64_s8(vld1q_s8(y1.qs + i*8));
        t.q[i][r]   = vreinterpretq_s8_s64(vzip1q_s64(p, q));
        t.q[i+1][r] = vreinterpretq_s8_s64(vzip2q_s64(p, q));
    }
    // As in compute_packed, every 32-value sum equals 256*high + low
    // exactly, using a signed low byte and rounding the upper byte.
    const auto s0 = qwen_pair::sums(y0), s1 = qwen_pair::sums(y1);
    t.low[r] = vcombine_s8(vmovn_s16(s0), vmovn_s16(s1));
    t.high[r] = vcombine_s8(vrshrn_n_s16(s0, 8), vrshrn_n_s16(s1, 8));
    t.d[r][0] = y0.d;
    t.d[r][1] = y1.d;
}

// Decode two successive Q4_K scale records once for all activation rows.
// Keep the minima as bytes until the end of each 256-value block.
static inline uint8x16_t metadata(const uint8_t *p, uint8x16_t & mn) {
    const auto low = vcombine_u8(vld1_u8(p), vld1_u8(p + 12));
    const uint8x16_t idx = {0,1,2,3,0,1,2,3,12,13,14,15,12,13,14,15};
    const auto tail = vqtbl1q_u8(vld1q_u8(p + 8), idx);
    const int8x16_t shift = {4,4,4,4,0,0,0,0,4,4,4,4,0,0,0,0};
    const auto upper = vshlq_u8(tail, shift);
    const auto hi = vreinterpretq_u32_u8(vsriq_n_u8(vshrq_n_u8(low, 2), upper, 4));
    const auto lo = vreinterpretq_u32_u8(vandq_u8(low, vdupq_n_u8(63)));
    mn = vreinterpretq_u8_u32(vuzp2q_u32(lo, hi));
    return vreinterpretq_u8_u32(vuzp1q_u32(lo, hi));
}

static inline float32x4_t duplicate_scale(const uint16_t *p, int g) {
    const auto v = vreinterpret_f16_u16(vld1_u16(p + 4*(g/2)));
    return vcvt_f32_f16((g&1) ? vzip2_f16(v, v) : vzip1_f16(v, v));
}

static inline float32x4_t row_scales(const Input & x, int r) {
    const auto v = vld1_f32(x.d[r]);
    return vcombine_f32(v, v);
}

template<int rows>
static inline void compute(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols) {
    const auto * w = static_cast<const block_q4_Kx8 *>(vx);
    const auto * a = static_cast<const block_q8_K *>(vy);
    static_assert(rows == 3 || rows == 4);
    constexpr int pairs = rows / 2;
    const int blocks = n / QK_K;
    Input packed[32];
    for (int b = 0; b < blocks; ++b) {
        prepare(packed[b], 0, a[b], a[b + blocks]);
        // SDOT needs two copies of row 2 when there is no fourth row.
        prepare(packed[b], 1, a[b + 2*blocks], a[b + (rows-1)*blocks]);
    }
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[4][pairs] = {};
        float32x4_t third[2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            const auto &y = packed[b];
            uint8x16x4_t mins;
            float32x4_t factor[4][pairs], f3[2];
            if constexpr (rows == 3) {
                for (int h = 0; h < 2; ++h)
                    f3[h] = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w->d + 4*h))), y.d[1][0]);
            }
            for (int g = 0; g < 4; ++g)
                for (int r = 0; r < pairs; ++r)
                    factor[g][r] = vmulq_f32(duplicate_scale(w->d, g), row_scales(y, r));
            for (int s = 0; s < 4; ++s) {
                const auto raw = metadata(w->scales + 24*s, mins.val[s]);
                int32x4_t dots[2][4][2] = {};
                for (int i = 0; i < 4; ++i) {
                    for (int g = 0; g < 4; ++g) {
                        const auto q = vld1q_u8(w->qs + 256*s + 64*i + 16*g);
                        const auto lo = vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15)));
                        const auto hi = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
                        for (int r = 0; r < pairs; ++r) {
                            dots[0][g][r] = vmmlaq_s32(dots[0][g][r], lo, y.q[8*s+i][r]);
                            dots[1][g][r] = vmmlaq_s32(dots[1][g][r], hi, y.q[8*s+i+4][r]);
                        }
                        if constexpr (rows == 3) {
                            dots[0][g][1] = vdotq_s32(dots[0][g][1], lo, y.q[8*s+i][1]);
                            dots[1][g][1] = vdotq_s32(dots[1][g][1], hi, y.q[8*s+i+4][1]);
                        }
                    }
                }
                // Each row keeps the original low-then-high FMA order.
                for (int h = 0; h < 2; ++h) {
                    for (int g = 0; g < 4; ++g) {
                        const uint8x16_t sm = {0,127,127,127,0,127,127,127,1,127,127,127,1,127,127,127};
                        const auto sel = vaddq_u8(sm, vdupq_n_u8(8*(g/2)+4*h+2*(g%2)));
                        const auto scale = vreinterpretq_s32_u8(vqtbl1q_u8(raw, sel));
                        for (int r = 0; r < pairs; ++r) {
                            const auto v = vcvtq_f32_s32(vmulq_s32(scale, dots[h][g][r]));
                            out[g][r] = vfmaq_f32(out[g][r], factor[g][r], v);
                        }
                    }
                    if constexpr (rows == 3) {
                        for (int g = 0; g < 2; ++g) {
                            const auto dot = vpaddq_s32(dots[h][2*g][1], dots[h][2*g+1][1]);
                            const uint8x16_t cm = {0,127,127,127,1,127,127,127,2,127,127,127,3,127,127,127};
                            const auto idx = vaddq_u8(cm, vdupq_n_u8(8*g+4*h));
                            const auto scale = vreinterpretq_s32_u8(vqtbl1q_u8(raw, idx));
                            const auto v = vcvtq_f32_s32(vmulq_s32(scale, dot));
                            third[g] = vfmaq_f32(third[g], f3[g], v);
                        }
                    }
                }
            }
            int32x4_t bias3[4];
            for (int g = 0; g < 4; ++g) {
                const uint8x16_t idx = {0,4,16,20,32,36,48,52,1,5,17,21,33,37,49,53};
                const auto selector = vaddq_u8(idx, vdupq_n_u8(8*(g/2)+2*(g%2)));
                const auto m = vreinterpretq_s8_u8(vqtbl4q_u8(mins, selector));
                for (int r = 0; r < 2; ++r) {
                    const auto hi = vmmlaq_s32(vdupq_n_s32(0), m, y.high[r]);
                    const auto bias = vmmlaq_s32(vshlq_n_s32(hi, 8), m, y.low[r]);
                    if constexpr (rows == 3) {
                        if (r == 1) {
                            bias3[g] = bias;
                            continue;
                        }
                    }
                    const auto ofs = vmulq_f32(duplicate_scale(w->dmin, g), row_scales(y, r));
                    out[g][r] = vmlsq_f32(out[g][r], vcvtq_f32_s32(bias), ofs);
                }
            }
            if constexpr (rows == 3) {
                for (int g = 0; g < 2; ++g) {
                    const auto bias = vuzp1q_s32(bias3[2*g], bias3[2*g+1]);
                    const auto ofs = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w->dmin + 4*g))), y.d[1][0]);
                    third[g] = vmlsq_f32(third[g], vcvtq_f32_s32(bias), ofs);
                }
            }
        }
        for (int g = 0; g < 2; ++g) {
            if constexpr (rows == 3) vst1q_f32(dst + 2*stride + col + 4*g, third[g]);
            for (int r = 0; r < pairs; ++r) {
                vst1q_f32(dst + 2*r*stride + col + 4*g, vuzp1q_f32(out[2*g][r], out[2*g+1][r]));
                vst1q_f32(dst + (2*r+1)*stride + col + 4*g, vuzp2q_f32(out[2*g][r], out[2*g+1][r]));
            }
        }
    }
}

// Preconditions: n is a positive multiple of 256, cols a multiple of
// eight, stride counts floats, and vy consists of rows independent
// block_q8_K arrays, not ggml_quantize_mat_t's four-row interleave.
static inline void multiply(int n, float *dst, size_t stride, const void *vx, const void *vy,
                            int cols, int rows) {
    const auto *a = static_cast<const block_q8_K *>(vy);
#if defined(QWEN_SIM_LANE)
    if (n == 2048) {
        qwen_pair::multiply(n, dst, stride, vx, vy, cols);
        if (rows == 3) qwen_lane::multiply(n, dst + 2*stride, vx, a + 2*(n/QK_K), cols);
        else qwen_pair::multiply(n, dst + 2*stride, stride, vx, a + 2*(n/QK_K), cols);
        return;
    }
#endif
    if (n > 32*QK_K) {
        qwen_pair::multiply(n, dst, stride, vx, vy, cols);
        if (rows == 3) qwen_single::multiply(n, dst + 2*stride, vx, a + 2*(n/QK_K), cols);
        else qwen_pair::multiply(n, dst + 2*stride, stride, vx, a + 2*(n/QK_K), cols);
        return;
    }
    if (rows == 3) compute<3>(n, dst, stride, vx, vy, cols);
    else compute<4>(n, dst, stride, vx, vy, cols);
}
}
