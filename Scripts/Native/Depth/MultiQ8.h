#pragma once
#include <arm_neon.h>

// b13721 CPU_REPACK q8_0_4x8 only. The activation rows are separate
// arrays of Q8_0 blocks, just as in PairQ8. No fourth row is read for 3.
namespace qwen_multi8 {
template <int Rows, int Groups>
static inline void tile(int nb, float *__restrict out, size_t stride,
                        const block_q8_0x4 *__restrict w, const block_q8_0 *__restrict x) {
    float32x4_t sums[Groups][Rows] = {};
    for (int i = 0; i < nb; ++i) {
        int8x16_t a[4], b[4];
#pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            const auto r0 = vreinterpretq_s64_s8(vld1q_s8(x[i].qs + 16*j));
            const auto r1 = vreinterpretq_s64_s8(vld1q_s8(x[nb+i].qs + 16*j));
            const auto r2 = vreinterpretq_s64_s8(vld1q_s8(x[2*nb+i].qs + 16*j));
            const auto r3 = Rows == 4 ? vreinterpretq_s64_s8(vld1q_s8(x[3*nb+i].qs + 16*j)) : r2;
            a[2*j] = vreinterpretq_s8_s64(vzip1q_s64(r0,r1));
            a[2*j+1] = vreinterpretq_s8_s64(vzip2q_s64(r0,r1));
            b[2*j] = vreinterpretq_s8_s64(vzip1q_s64(r2,r3));
            b[2*j+1] = vreinterpretq_s8_s64(vzip2q_s64(r2,r3));
        }
        const uint16x4_t raw = {x[i].d, x[nb+i].d, x[2*nb+i].d, Rows == 4 ? x[3*nb+i].d : x[2*nb+i].d};
        const auto scales = vcvt_f32_f16(vreinterpret_f16_u16(raw));
        int32x4_t q[Groups][4] = {};
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
#pragma clang loop unroll(full)
            for (int g = 0; g < Groups; ++g) {
                const auto &block = w[g*nb+i];
                const auto lo = vld1q_s8(block.qs + 32*j);
                const auto hi = vld1q_s8(block.qs + 32*j + 16);
                q[g][0] = vmmlaq_s32(q[g][0], lo, a[j]);
                q[g][1] = vmmlaq_s32(q[g][1], hi, a[j]);
                if constexpr (Rows == 4) {
                    q[g][2] = vmmlaq_s32(q[g][2], lo, b[j]);
                    q[g][3] = vmmlaq_s32(q[g][3], hi, b[j]);
                } else {
                    q[g][2] = vdotq_s32(q[g][2], lo, b[j]);
                    q[g][3] = vdotq_s32(q[g][3], hi, b[j]);
                }
            }
        }
#pragma clang loop unroll(full)
        for (int g = 0; g < Groups; ++g) {
            const auto &block = w[g*nb+i];
            const auto p0 = q[g][0], p1 = q[g][1], p2 = q[g][2], p3 = q[g][3];
            int32x4_t dots[Rows];
            dots[0] = vuzp1q_s32(p0,p1);
            dots[1] = vuzp2q_s32(p0,p1);
            if constexpr (Rows == 4) {
                dots[2] = vuzp1q_s32(p2,p3);
                dots[3] = vuzp2q_s32(p2,p3);
            } else dots[2] = vpaddq_s32(p2,p3);
            const auto d = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(block.d)));
#pragma clang loop unroll(full)
            for (int row = 0; row < Rows; ++row)
                sums[g][row] = vfmaq_f32(sums[g][row], vcvtq_f32_s32(dots[row]), vmulq_n_f32(d, scales[row]));
        }
    }
    for (int g = 0; g < Groups; ++g)
        for (int row = 0; row < Rows; ++row) vst1q_f32(out + stride*row + g*4, sums[g][row]);
}

template<int Rows, int Groups>
static inline void run(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols) {
    const auto *w = static_cast<const block_q8_0x4 *>(vx);
    const auto *x = static_cast<const block_q8_0 *>(vy);
    const int nb = n/QK8_0;
    if constexpr (Groups == 2) {
        for (; cols >= 8; cols -= 8, w += 2*nb, dst += 8) tile<Rows,2>(nb,dst,stride,w,x);
    }
    for (; cols >= 4; cols -= 4, w += nb, dst += 4) tile<Rows,1>(nb,dst,stride,w,x);
}

static inline void multiply(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols, int rows) {
    if (rows == 3) run<3,2>(n,dst,stride,vx,vy,cols);
    else if (rows == 4) run<4,2>(n,dst,stride,vx,vy,cols);
}
} // namespace qwen_multi8
