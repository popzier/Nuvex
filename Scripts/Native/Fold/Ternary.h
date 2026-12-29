#pragma once
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <assert.h>
#include <string.h>

// Signed ternary IQ1_S packed for four output channels. One 32-value
// group per channel shares a scale m and a sign s for the ±1/8 offset.
// Put s in both the grid and scale. Then m*(8*q+s) = (s*m)*(8*s*q+1).
typedef struct {
    float d[4];
    int8_t sc[8][4];
    int8_t w[8][2][16];
} qwen_fold_block;
typedef char qwen_fold_size[sizeof(qwen_fold_block) == 4 * 76 ? 1 : -1];
static uint32_t qwen_fold_lut[4096];
static dispatch_once_t qwen_fold_once;
static void qwen_fold_init(void *unused) {
    (void)unused;
    for (int i = 0; i < 4096; ++i) {
        int8_t a[8];
        memcpy(a, &iq1s_grid[i & 2047], 8);
        uint32_t v = 0;
        for (int j = 0; j < 8; ++j) {
            const unsigned t = (unsigned)((i & 2048) ? -a[j] : a[j]);
            v |= (t & 3u) << (8 * (j & 3) + 2 * (j >> 2));
        }
        qwen_fold_lut[i] = v;
    }
}
// Only complete groups of four rows. The production tile holds 64.
static inline void qwen_fold_pack(int n, void *buf, const void *src) {
    assert(n >= 0 && !(n & 3));
    const block_iq1_s *x = (const block_iq1_s *)src;
    qwen_fold_block *p = (qwen_fold_block *)buf;
    dispatch_once_f(&qwen_fold_once, NULL, qwen_fold_init);
    for (int r = 0; r < n; r += 4, x += 32, p += 8) {
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                const block_iq1_s *b = x + 8 * j + i;
                float16_t d;
                memcpy(&d, &b->d, 2);
                p[i].d[j] = (float)d;
                const uint16x8_t h = vld1q_u16(b->qh);
                const uint16x8_t neg = vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(h), 15));
                const uint16x8_t sign = vandq_u16(neg, vdupq_n_u16(0x0808));
                const uint16x8_t h2 = vshrq_n_u16(h, 6);
                const uint16x8_t first = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h, h, 5), sign);
                const uint16x8_t second = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h2, h2, 5), sign);
                const uint16x8x2_t high = vzipq_u16(first, second);
                const uint8x16x2_t q0 = vzipq_u8(vld1q_u8(b->qs), vreinterpretq_u8_u16(high.val[0]));
                const uint8x16x2_t q1 = vzipq_u8(vld1q_u8(b->qs + 16), vreinterpretq_u8_u16(high.val[1]));
                const uint16x8_t sc = vorrq_u16(vandq_u16(vshrq_n_u16(h, 11), vdupq_n_u16(14)), vdupq_n_u16(1));
                const uint8x8_t codes = vmovn_u16(vsubq_u16(veorq_u16(sc, neg), neg));
                uint64_t raw = vget_lane_u64(vreinterpret_u64_u8(codes), 0);
                uint64_t ids[8];
                memcpy(ids, &q0, 32);
                memcpy(ids + 4, &q1, 32);
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    uint64_t a = ids[k];
                    __asm__("" : "+r"(a));
                    p[i].sc[k][j] = (int8_t)(raw >> (8 * k));
                    uint32_t lo = qwen_fold_lut[(uint16_t)a] | qwen_fold_lut[(uint16_t)(a >> 16)] << 4;
                    uint32_t hi = qwen_fold_lut[(uint16_t)(a >> 32)] | qwen_fold_lut[(uint16_t)(a >> 48)] << 4;
                    memcpy(&p[i].w[k][0][j * 4], &lo, 4);
                    memcpy(&p[i].w[k][1][j * 4], &hi, 4);
                }
            }
        }
    }
}

#define QWEN_FOLD_INLINE static inline __attribute__((always_inline))
QWEN_FOLD_INLINE int32x4_t qwen_fold_dot(int32x4_t s, int8x16_t v, int8x16_t a) {
    const int8x16_t m = vdupq_n_s8(-64);
    s = vdotq_laneq_s32(s, vshlq_n_s8(v, 6), a, 0);
    s = vdotq_laneq_s32(s, vandq_s8(vshlq_n_s8(v, 4), m), a, 1);
    s = vdotq_laneq_s32(s, vandq_s8(vshlq_n_s8(v, 2), m), a, 2);
    return vdotq_laneq_s32(s, vandq_s8(v, m), a, 3);
}

QWEN_FOLD_INLINE void qwen_fold_kernel(int n, int count, float *const dst[], const qwen_fold_block *p,
                                       const void *const inputs[]) {
    int16_t sums[4][8][8];
    for (int t = 0; t < count; ++t) {
        const block_q8_K *a = (const block_q8_K *)inputs[t];
        for (int i = 0; i < 8; ++i) {
            // Do not assume stored block sums are present for zero blocks.
            for (int k = 0; k < 8; ++k) {
                const int8_t *v = a[i].qs + 32 * k;
                sums[t][i][k] = vaddlvq_s8(vld1q_s8(v)) + vaddlvq_s8(vld1q_s8(v + 16));
            }
        }
    }
    for (int r = 0; r < n; r += 4, p += 8) {
        float32x4_t out[4] = {0};
#pragma clang loop unroll(disable)
        for (int i = 0; i < 8; ++i) {
            int32x4_t acc[4] = {0};
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                uint32_t word;
                memcpy(&word, p[i].sc[k], 4);
                const int16x4_t sc = vget_low_s16(vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(word))));
                const int8x16_t lo = vld1q_s8(p[i].w[k][0]);
                const int8x16_t hi = vld1q_s8(p[i].w[k][1]);
                for (int t = 0; t < count; ++t) {
                    const int8_t *v = ((const block_q8_K *)inputs[t])[i].qs + 32 * k;
                    int32x4_t s = qwen_fold_dot(vdupq_n_s32(0), lo, vld1q_s8(v));
                    s = qwen_fold_dot(s, hi, vld1q_s8(v + 16));
                    // Each signed code is scaled by 64. Divide by 8 to
                    // retain the factor of 8 on the ternary contribution.
                    // The final magnitude is at most 256*128*9*15 < 2^24.
                    int32x4_t d = vsraq_n_s32(vdupq_n_s32(sums[t][i][k]), s, 3);
                    acc[t] = vmlaq_s32(acc[t], d, vmovl_s16(sc));
                }
            }
            float32x4_t d = vld1q_f32(p[i].d);
            for (int t = 0; t < count; ++t) {
                const float scale = ((const block_q8_K *)inputs[t])[i].d;
                out[t] = vfmaq_f32(out[t], vmulq_n_f32(d, scale), vcvtq_n_f32_s32(acc[t], 3));
            }
        }
        for (int t = 0; t < count; ++t) vst1q_f32(dst[t] + r, out[t]);
    }
}
static inline void qwen_fold_run(int n, int count, float *const dst[], const void *buf,
                                 const void *const inputs[]) {
    assert(n >= 0 && !(n & 3) && count >= 1 && count <= 4);
    const qwen_fold_block *p = (const qwen_fold_block *)buf;
    switch (count) {
    case 1:
        qwen_fold_kernel(n, 1, dst, p, inputs);
        break;
    case 2:
        qwen_fold_kernel(n, 2, dst, p, inputs);
        break;
    case 3:
        qwen_fold_kernel(n, 3, dst, p, inputs);
        break;
    case 4:
        qwen_fold_kernel(n, 4, dst, p, inputs);
        break;
    }
}
#undef QWEN_FOLD_INLINE
