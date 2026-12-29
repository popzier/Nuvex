#pragma once
// Match two b13721 q8_0_4x8 GEMV calls. Process two groups of four
// columns together to share each activation load and interleave.
#include <arm_neon.h>

namespace qwen_pair8 {
template<int groups>
static inline void tile(int blocks, float *dst, size_t stride,
                        const block_q8_0x4 *w, const block_q8_0 *a) {
    float32x4_t sum[groups][2] = {};
    for (int i=0; i<blocks; ++i) {
        const auto &x = a[i], &y = a[blocks+i];
        int8x16_t pack[4];
        for (int j=0;j<4;++j)
            pack[j] = vcombine_s8(vld1_s8(x.qs+8*j), vld1_s8(y.qs+8*j));
        const auto sx = vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(x.d)));
        const auto sy = vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(y.d)));
        for (int g=0;g<groups;++g) {
            const auto &b=w[g*blocks+i];
            int32x4_t prod[2] = {};
            for (int j=0;j<4;++j) {
                prod[0]=vmmlaq_s32(prod[0], vld1q_s8(b.qs+j*32), pack[j]);
                prod[1]=vmmlaq_s32(prod[1], vld1q_s8(b.qs+j*32+16), pack[j]);
            }
            const auto dot=vuzpq_s32(prod[0],prod[1]);
            const auto sw=vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b.d)));
            sum[g][0]=vfmaq_f32(sum[g][0],vcvtq_f32_s32(dot.val[0]),vmulq_f32(sx,sw));
            sum[g][1]=vfmaq_f32(sum[g][1],vcvtq_f32_s32(dot.val[1]),vmulq_f32(sy,sw));
        }
    }
    for (int g=0;g<groups;++g) {
        vst1q_f32(dst+4*g,sum[g][0]);
        vst1q_f32(dst+4*g+stride,sum[g][1]);
    }
}

static inline void multiply(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols) {
    const int blocks=n/QK8_0;
    const auto *w=static_cast<const block_q8_0x4 *>(vx);
    const auto *a=static_cast<const block_q8_0 *>(vy);
    for (;cols>=8;cols-=8,w+=2*blocks,dst+=8) tile<2>(blocks,dst,stride,w,a);
    if (cols==4) tile<1>(blocks,dst,stride,w,a);
}
}
