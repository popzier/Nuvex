#pragma once
#include "PairQ8.h"
#include "MultiQ8.h"

// Reuse activation interleaves and scales across a chunk of output columns.
// Input and weights retain b13721's original Q8_0 and Q8_0x4 layouts.
namespace qwen_packed8 {
template <int Rows> struct alignas(16) Input {
    int8x16_t q[4][Rows == 2 ? 1 : 2];
    float32x4_t d;
};

template <int Rows>
static inline void pack(int nb, Input<Rows> *__restrict p, const block_q8_0 *__restrict x) {
    for (int i = 0; i < nb; ++i) {
#pragma clang loop unroll(full)
        for (int r = 0; r < Rows; r += 2) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const auto a = vreinterpretq_s64_s8(vld1q_s8(x[i + r * nb].qs + 16 * j));
                const auto b =
                    r + 1 < Rows ? vreinterpretq_s64_s8(vld1q_s8(x[i + (r + 1) * nb].qs + 16 * j)) : a;
                p[i].q[2 * j][r / 2] = vreinterpretq_s8_s64(vzip1q_s64(a, b));
                p[i].q[2 * j + 1][r / 2] = vreinterpretq_s8_s64(vzip2q_s64(a, b));
            }
        }
        const uint16x4_t raw = {x[i].d, x[nb + i].d, Rows >= 3 ? x[2 * nb + i].d : uint16_t(0),
                                Rows == 4 ? x[3 * nb + i].d : uint16_t(0)};
        p[i].d = vcvt_f32_f16(vreinterpret_f16_u16(raw));
    }
}

template <int Rows, int Groups>
static inline void tile(int nb, float *__restrict out, size_t stride, const block_q8_0x4 *__restrict w,
                        const Input<Rows> *__restrict x) {
    float32x4_t sums[Groups][Rows] = {};
    for (int i = 0; i < nb; ++i) {
        int32x4_t q[Groups][4] = {};
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
#pragma clang loop unroll(full)
            for (int g = 0; g < Groups; ++g) {
                const auto &b = w[g * nb + i];
                const auto lo = vld1q_s8(b.qs + 32 * j), hi = vld1q_s8(b.qs + 32 * j + 16);
                const auto a = x[i].q[j][0];
                q[g][0] = vmmlaq_s32(q[g][0], lo, a);
                q[g][1] = vmmlaq_s32(q[g][1], hi, a);
                if constexpr (Rows == 4) {
                    q[g][2] = vmmlaq_s32(q[g][2], lo, x[i].q[j][1]);
                    q[g][3] = vmmlaq_s32(q[g][3], hi, x[i].q[j][1]);
                } else if constexpr (Rows == 3) {
                    q[g][2] = vdotq_s32(q[g][2], lo, x[i].q[j][1]);
                    q[g][3] = vdotq_s32(q[g][3], hi, x[i].q[j][1]);
                }
            }
        }
#pragma clang loop unroll(full)
        for (int g = 0; g < Groups; ++g) {
            int32x4_t dots[Rows];
            dots[0] = vuzp1q_s32(q[g][0], q[g][1]);
            dots[1] = vuzp2q_s32(q[g][0], q[g][1]);
            if constexpr (Rows == 4) {
                dots[2] = vuzp1q_s32(q[g][2], q[g][3]);
                dots[3] = vuzp2q_s32(q[g][2], q[g][3]);
            } else if constexpr (Rows == 3)
                dots[2] = vpaddq_s32(q[g][2], q[g][3]);
            const auto d = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w[g * nb + i].d)));
#pragma clang loop unroll(full)
            for (int r = 0; r < Rows; ++r)
                sums[g][r] = vfmaq_f32(sums[g][r], vcvtq_f32_s32(dots[r]), vmulq_n_f32(d, x[i].d[r]));
        }
    }
    for (int g = 0; g < Groups; ++g)
        for (int r = 0; r < Rows; ++r)
            vst1q_f32(out + stride * r + 4 * g, sums[g][r]);
}

// Restrict scratch to this frame. Only initialized blocks are touched, e.g.
// n=2048 takes 5/9 KiB of live data. Worst case n=8192 takes 20/36 KiB.
template <int Rows>
static __attribute__((noinline)) void run(int n, float *dst, size_t stride, const void *vx, const void *vy,
                                          int cols) {
    const auto *w = static_cast<const block_q8_0x4 *>(vx);
    const int nb = n / QK8_0;
    Input<Rows> p[8192 / QK8_0];
    pack<Rows>(nb, p, static_cast<const block_q8_0 *>(vy));
    for (; cols >= 8; cols -= 8, dst += 8, w += 2 * nb)
        tile<Rows, 2>(nb, dst, stride, w, p);
    if (cols == 4)
        tile<Rows, 1>(nb, dst, stride, w, p);
}

// With very few columns the extra stores cost more than the saved interleaves.
static inline bool eligible(int n, int cols) {
    return n > 0 && n <= 8192 && n % QK8_0 == 0 && cols >= 32 && cols % 4 == 0;
}
static inline void pair(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols) {
    if (eligible(n, cols))
        run<2>(n, dst, stride, vx, vy, cols);
    else
        qwen_pair8::multiply(n, dst, stride, vx, vy, cols);
}
static inline void multiply(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols,
                            int rows) {
    if (!eligible(n, cols))
        qwen_multi8::multiply(n, dst, stride, vx, vy, cols, rows);
    else if (rows == 3)
        run<3>(n, dst, stride, vx, vy, cols);
    else if (rows == 4)
        run<4>(n, dst, stride, vx, vy, cols);
}
} // namespace qwen_packed8
