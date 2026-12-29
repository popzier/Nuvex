#pragma once
// Native Q4_Kx8 weights. Cover four consecutive outputs of an eight-output
// block, keeping at most eight SMMLA accumulators live for a 4-row product.
#include "MultiQ4.h"

namespace qwen_linear {
using namespace qwen_multi4;

template<bool upper>
static inline void scales(const uint8_t *src, uint8x16_t &sc, uint8x16_t &mn) {
    using Word = uint32_t __attribute__((aligned(1), may_alias));
    const auto v = vld3q_u32(reinterpret_cast<const Word *>(src));
    const auto a = vreinterpretq_u8_u32(v.val[0]);
    const auto b = vreinterpretq_u8_u32(v.val[1]);
    if constexpr (upper) {
        const auto t = vreinterpretq_u8_u32(v.val[2]);
        sc = vsriq_n_u8(vshrq_n_u8(a, 2), vshlq_n_u8(t, 4), 4);
        mn = vsriq_n_u8(vshrq_n_u8(b, 2), t, 4);
    } else {
        sc = vandq_u8(a, vdupq_n_u8(63));
        mn = vandq_u8(b, vdupq_n_u8(63));
    }
}

// Row three is duplicated in the last input pair for a 3-row product. No
// fourth row is read or written. Multiplication order matches MultiQ4.h.
template<int rows, bool upper>
static inline void half(int blocks, float *dst, size_t stride,
                        const block_q4_Kx8 *w, const Input<(rows+1)/2> *x) {
    constexpr int groups = (rows+1)/2;
    constexpr int first = upper ? 4 : 0;
    float32x4_t out[2][groups] = {};
    for (int b=0; b<blocks; ++b) {
        const auto &y = x[b];
        float32x4_t factor[2][groups];
        for (int g=0; g<2; ++g)
            for (int r=0; r<groups; ++r)
                factor[g][r] = vmulq_f32(weight_scale(w[b].d+first,g),row_scales(y,r));
        uint8x16x2_t minima;
#pragma clang loop unroll(full)
        for (int k=0; k<2; ++k) {
            uint8x16_t sc;
            scales<upper>(w[b].scales+48*k, sc, minima.val[k]);
#pragma clang loop unroll(full)
            for (int j=0; j<2; ++j) {
                const int s = 2*k+j;
                int32x4_t sums[2][2][groups] = {};
#pragma clang loop unroll(full)
                for (int i=0; i<4; ++i) {
                    for (int g=0; g<2; ++g) {
                        const auto q = vld1q_u8(w[b].qs+256*s+64*i+first*8+16*g);
                        const auto l = vreinterpretq_s8_u8(vandq_u8(q,vdupq_n_u8(15)));
                        const auto h = vreinterpretq_s8_u8(vshrq_n_u8(q,4));
                        for (int r=0; r<groups; ++r) {
                            sums[0][g][r] = vmmlaq_s32(sums[0][g][r],l,y.q[8*s+i][r]);
                            sums[1][g][r] = vmmlaq_s32(sums[1][g][r],h,y.q[8*s+i+4][r]);
                        }
                    }
                }
                for (int h=0; h<2; ++h) {
                    for (int g=0; g<2; ++g) {
                        const uint8x16_t mask = {0,127,127,127,0,127,127,127,1,127,127,127,1,127,127,127};
                        const auto sel = vaddq_u8(mask,vdupq_n_u8(j*8+h*4+g*2));
                        const auto mul = vreinterpretq_s32_u8(vqtbl1q_u8(sc,sel));
                        for (int r=0; r<groups; ++r) {
                            const auto dot = vcvtq_f32_s32(vmulq_s32(mul,sums[h][g][r]));
                            out[g][r] = vfmaq_f32(out[g][r],factor[g][r],dot);
                        }
                    }
                }
            }
        }
        for (int g=0; g<2; ++g) {
            const uint8x16_t index = {0,4,8,12,16,20,24,28,1,5,9,13,17,21,25,29};
            const auto mn = vreinterpretq_s8_u8(vqtbl2q_u8(minima,vaddq_u8(index,vdupq_n_u8(2*g))));
            for (int r=0; r<groups; ++r) {
                const auto hi = vmmlaq_s32(vdupq_n_s32(0),mn,y.high[r]);
                const auto bias = vmmlaq_s32(vshlq_n_s32(hi,8),mn,y.low[r]);
                const auto coef = vmulq_f32(weight_scale(w[b].dmin+first,g),row_scales(y,r));
                out[g][r] = vmlsq_f32(out[g][r],vcvtq_f32_s32(bias),coef);
            }
        }
    }
    for (int r=0; r<groups; ++r) {
        vst1q_f32(dst+first+2*r*stride,vuzp1q_f32(out[0][r],out[1][r]));
        if (2*r+1<rows) vst1q_f32(dst+first+(2*r+1)*stride,vuzp2q_f32(out[0][r],out[1][r]));
    }
}
template<int rows>
static __attribute__((noinline)) void split(int n, float *dst, size_t stride, const void *vx,
                                          const Input<(rows+1)/2> *y, int cols) {
    const auto *w = static_cast<const block_q4_Kx8 *>(vx);
    int blocks = n/QK_K;
    for (int i=0; i<cols; i+=8, w+=blocks) {
        half<rows,false>(blocks,dst+i,stride,w,y);
        half<rows,true>(blocks,dst+i,stride,w,y);
    }
}
}
