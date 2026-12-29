#pragma once
// Include after ggml-cpu/repack.h on AArch64 with I8MM.
#include <arm_neon.h>
#include "SingleQ4.h"

namespace qwen_pair5 {
// Two consecutive Q8_K rows, separated by n / QK_K blocks. The output
// stride counts floats, n is a multiple of 256 and cols a multiple of 8.
static inline void multiply(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols) {
    const auto *w = static_cast<const block_q5_Kx8 *>(vx);
    const auto *a = static_cast<const block_q8_K *>(vy);
    const int blocks = n / QK_K;
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[2][2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            const auto &y0 = a[b], &y1 = a[b + blocks];
            float32x4_t factor[2][2], offset[2][2];
            int16x8_t sums[2];
            for (int r = 0; r < 2; ++r) {
                const auto &y = r == 0 ? y0 : y1;
                // GGML can leave the sums uninitialized for a zero block.
                sums[r] = y.d == 0.0f ? vdupq_n_s16(0)
                                     : vpaddq_s16(vld1q_s16(y.bsums), vld1q_s16(y.bsums + 8));
                for (int g = 0; g < 2; ++g) {
                    const auto d = vreinterpret_f16_u16(vld1_u16(w->d + 4*g));
                    const auto m = vreinterpret_f16_u16(vld1_u16(w->dmin + 4*g));
                    factor[r][g] = vmulq_n_f32(vcvt_f32_f16(d), y.d);
                    offset[r][g] = vmulq_n_f32(vcvt_f32_f16(m), y.d);
                }
            }
            for (int s = 0; s < 4; ++s) {
                int32x4_t dots[2][4] = {};
                // Keep these loads inside the sub-block loop. Hoisting all
                // 16 QH vectors forces Clang to spill them to the stack.
                const auto *qh = w->qh;
                asm volatile("" : "+r"(qh));
                const auto shift = vdupq_n_s8(-2*s);
                for (int i = 0; i < 4; ++i) {
                    const int base = s*64 + i*8;
                    const auto lo = vcombine_s8(vld1_s8(y0.qs + base), vld1_s8(y1.qs + base));
                    const auto hi = vcombine_s8(vld1_s8(y0.qs + base + 32), vld1_s8(y1.qs + base + 32));
                    for (int j = 0; j < 4; ++j) {
                        const int k = 64*i + 16*j;
                        const auto q = vld1q_u8(w->qs + 256*s + k);
                        // Bits 2*s and 2*s+1 supply bit 4 for the two nibbles.
                        const auto h = vshlq_u8(vld1q_u8(qh + k), shift);
                        const auto qlo = vsliq_n_u8(q, vandq_u8(h, vdupq_n_u8(1)), 4);
                        const auto qhi = vsriq_n_u8(vshlq_n_u8(vandq_u8(h, vdupq_n_u8(2)), 3), q, 4);
                        dots[0][j] = vmmlaq_s32(dots[0][j], vreinterpretq_s8_u8(qlo), lo);
                        dots[1][j] = vmmlaq_s32(dots[1][j], vreinterpretq_s8_u8(qhi), hi);
                    }
                }
                // Q5_K and Q4_K share the same 6-bit scale/min layout.
                int16x8_t sc[2], mn[2];
                qwen_single::unpack(w->scales + 24*s, sc, mn);
                for (int half = 0; half < 2; ++half) {
                    for (int g = 0; g < 2; ++g) {
                        const auto d = vuzpq_s32(dots[half][2*g], dots[half][2*g+1]);
                        const auto scale = vmovl_s16(g ? vget_high_s16(sc[half]) : vget_low_s16(sc[half]));
                        for (int r = 0; r < 2; ++r) {
                            const auto dot = vcvtq_f32_s32(vmulq_s32(scale, d.val[r]));
                            out[r][g] = vfmaq_f32(out[r][g], factor[r][g], dot);
                        }
                    }
                }
                // b13721's Q5_K GEMV subtracts bias every 64 values.
                for (int r = 0; r < 2; ++r) {
                    auto b0 = vmull_laneq_s16(vget_low_s16(mn[0]), sums[r], 0);
                    auto b1 = vmull_high_laneq_s16(mn[0], sums[r], 0);
                    b0 = vmlal_laneq_s16(b0, vget_low_s16(mn[1]), sums[r], 1);
                    b1 = vmlal_high_laneq_s16(b1, mn[1], sums[r], 1);
                    out[r][0] = vmlsq_f32(out[r][0], offset[r][0], vcvtq_f32_s32(b0));
                    out[r][1] = vmlsq_f32(out[r][1], offset[r][1], vcvtq_f32_s32(b1));
                    sums[r] = vextq_s16(sums[r], sums[r], 2);
                }
            }
        }
        for (int r = 0; r < 2; ++r)
            for (int g = 0; g < 2; ++g)
                vst1q_f32(dst + r*stride + col + 4*g, out[r][g]);
    }
}
}
