#pragma once
#include "PairQ5.h"
namespace qwen_multi5 {
// Process two pairs of independent rows with one stream of Q5_K blocks.
struct Inputs {
    int8x16_t q[32][2];
    int16x8_t sum[4];
    float d[4];
};
static inline void multiply(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols, int rows) {
    const auto *w = static_cast<const block_q5_Kx8 *>(vx);
    const auto *a = static_cast<const block_q8_K *>(vy);
    const int blocks = n / QK_K;
    Inputs inputs[8];
    if (blocks > 8) {
        qwen_pair5::multiply(n, dst, stride, vx, vy, cols);
        if (rows == 4) qwen_pair5::multiply(n, dst+2*stride, stride, vx, a+2*blocks, cols);
        else ggml_gemv_q5_K_8x8_q8_K(n, dst+2*stride, stride, vx, a+2*blocks, 1, cols);
        return;
    }
    // For three inputs, duplicate the last one in the unused I8MM lane.
    // Store only real rows. A zero Q8_K block can have undefined sums.
    for (int b = 0; b < blocks; ++b) {
        for (int r = 0; r < 4; ++r) {
            const auto &y = a[b + (r < rows ? r : 2)*blocks];
            inputs[b].sum[r] = y.d == 0.0f ? vdupq_n_s16(0) :
                              vpaddq_s16(vld1q_s16(y.bsums), vld1q_s16(y.bsums + 8));
            inputs[b].d[r] = y.d;
        }
        for (int p = 0; p < 2; ++p) {
            const auto &y0 = a[b + 2*p*blocks], &y1 = a[b + (2*p+1 < rows ? 2*p+1 : 2)*blocks];
            for (int i = 0; i < 32; i += 2) {
                auto l = vreinterpretq_s64_s8(vld1q_s8(y0.qs+8*i)), h = vreinterpretq_s64_s8(vld1q_s8(y1.qs+8*i));
                inputs[b].q[i][p] = vreinterpretq_s8_s64(vzip1q_s64(l,h));
                inputs[b].q[i+1][p] = vreinterpretq_s8_s64(vzip2q_s64(l,h));
            }
        }
    }
    for (int col = 0; col < cols; col += 8) {
        float32x4_t out[4][2] = {};
        for (int b = 0; b < blocks; ++b, ++w) {
            const auto &act = inputs[b];
            float32x4_t factor[4][2], offset[4][2];
            int16x8_t sums[4];
            for (int r = 0; r < 4; ++r) {
                sums[r] = act.sum[r];
                for (int g=0; g<2; ++g) {
                    factor[r][g] = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w->d+4*g))), act.d[r]);
                    offset[r][g] = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w->dmin+4*g))), act.d[r]);
                }
            }
            for (int s=0; s<4; ++s) {
                int32x4_t dots[2][2][4] = {};
                const auto *qh = w->qh;
                // Keep the high-bit plane inside this loop to avoid register spills.
                asm volatile("" : "+r"(qh));
                const auto shift = vdupq_n_s8(-2*s);
                for (int i=0; i<4; ++i) {
                    const int base = s*8+i;
                    for (int j=0;j<4;++j) {
                        int k=64*i+16*j;
                        auto q=vld1q_u8(w->qs+256*s+k);
                        auto h=vshlq_u8(vld1q_u8(qh+k),shift);
                        auto qlo=vsliq_n_u8(q,vandq_u8(h,vdupq_n_u8(1)),4);
                        auto qhi=vsriq_n_u8(vshlq_n_u8(vandq_u8(h,vdupq_n_u8(2)),3),q,4);
                        for (int p=0;p<2;++p) {
                            dots[p][0][j]=vmmlaq_s32(dots[p][0][j],vreinterpretq_s8_u8(qlo),act.q[base][p]);
                            dots[p][1][j]=vmmlaq_s32(dots[p][1][j],vreinterpretq_s8_u8(qhi),act.q[base+4][p]);
                        }
                    }
                }
                int16x8_t sc[2],mn[2];
                qwen_single::unpack(w->scales+24*s,sc,mn);
                for (int half=0;half<2;++half) {
                    for (int g=0;g<2;++g) {
                        auto scale=vmovl_s16(g?vget_high_s16(sc[half]):vget_low_s16(sc[half]));
                        for(int p=0;p<2;++p) {
                            auto d=vuzpq_s32(dots[p][half][2*g],dots[p][half][2*g+1]);
                            for(int r=0;r<2;++r) {
                                auto value=vcvtq_f32_s32(vmulq_s32(scale,d.val[r]));
                                out[p*2+r][g]=vfmaq_f32(out[p*2+r][g],factor[p*2+r][g],value);
                            }
                        }
                    }
                }
                for(int r=0;r<4;++r) {
                    auto b0=vmull_laneq_s16(vget_low_s16(mn[0]),sums[r],0);
                    auto b1=vmull_high_laneq_s16(mn[0],sums[r],0);
                    b0=vmlal_laneq_s16(b0,vget_low_s16(mn[1]),sums[r],1);
                    b1=vmlal_high_laneq_s16(b1,mn[1],sums[r],1);
                    out[r][0]=vmlsq_f32(out[r][0],offset[r][0],vcvtq_f32_s32(b0));
                    out[r][1]=vmlsq_f32(out[r][1],offset[r][1],vcvtq_f32_s32(b1));
                    sums[r]=vextq_s16(sums[r],sums[r],2);
                }
            }
        }
        for(int r=0;r<rows;++r)
            for(int g=0;g<2;++g) vst1q_f32(dst+r*stride+col+4*g,out[r][g]);
    }
}
}
