#pragma once
// Include once in ggml-cpu/arch/arm/quants.c under the simulator DOTPROD guard.
// Contiguous 2048-wide gate/up tiles only. Each output lane follows the exact
// original order of the eight block FMAs. The integer numerator is bounded
// by 256 * 128 * 9 * 15 < 2^24, so converting with a factor of 1/8 is exact.
#include "IQ1S.h"

void qwen_iq1_s_rows(int nr, float *dst, const void *vx, const void *vy);
void qwen_iq1_s_shared(int nr, float *dst0, float *dst1, const void *vx, const void *vy0, const void *vy1);
void qwen_iq1_m_rows(int nr, float *dst, const void *vx, const void *vy);
void qwen_iq1_m_shared(int nr, float *dst0, float *dst1, const void *vx, const void *vy0, const void *vy1);

static inline __attribute__((always_inline)) int32x4_t qwen_iq1_s_partial(const block_iq1_s *x,
                                                                          const block_q8_K *y,
                                                                          float16_t *scale) {
    const uint16x8_t h = vld1q_u16(x->qh);
    const uint16x8_t sign =
        vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(h), 15)), vdupq_n_u16(0x0808));
    // Each word stores four 3-bit high fields and one shared sign.
    // Place the first pair in bits 0..2 and 8..10, then repeat for the second.
    const uint16x8_t h2 = vshrq_n_u16(h, 6);
    const uint16x8_t first = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h, h, 5), sign);
    const uint16x8_t second = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h2, h2, 5), sign);
    const uint16x8x2_t high = vzipq_u16(first, second);
    const uint8x16x2_t q0 = vzipq_u8(vld1q_u8(x->qs), vreinterpretq_u8_u16(high.val[0]));
    const uint8x16x2_t q1 = vzipq_u8(vld1q_u8(x->qs + 16), vreinterpretq_u8_u16(high.val[1]));
    const int8_t *v = y->qs;
    const int32x4_t p0 = qwen_iq1s_dot64(q0.val[0], v);
    const int32x4_t p1 = qwen_iq1s_dot64(q0.val[1], v + 64);
    const int32x4_t p2 = qwen_iq1s_dot64(q1.val[0], v + 128);
    const int32x4_t p3 = qwen_iq1s_dot64(q1.val[1], v + 192);
    const int16x8_t sc =
        vreinterpretq_s16_u16(vorrq_u16(vandq_u16(vshrq_n_u16(h, 11), vdupq_n_u16(14)), vdupq_n_u16(1)));
    // 32 * 9 * 128 exceeds INT16_MAX. Retain 32 bits through scaling.
    const int32x4_t a = vpaddq_s32(p0, p1);
    const int32x4_t b = vpaddq_s32(p2, p3);
    const int32x4_t lo = vmulq_s32(a, vmovl_s16(vget_low_s16(sc)));
    memcpy(scale, &x->d, sizeof *scale);
    return vmlaq_s32(lo, b, vmovl_high_s16(sc));
}

// One activation vector, 4 output rows in parallel.
void qwen_iq1_s_rows(int nr, float *dst, const void *vx, const void *vy) {
    const block_iq1_s *__restrict x = (const block_iq1_s *)vx;
    const block_q8_K *__restrict y = (const block_q8_K *)vy;
    dispatch_once_f(&qwen_iq1m_once, NULL, qwen_iq1m_init);
    const int full = nr & ~3;
    for (int r = 0; r < full; r += 4) {
        float32x4_t sum = vdupq_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < 8; ++i) {
            const block_iq1_s *w = x + r * 8 + i;
            const block_q8_K *v = y + i;
            float16_t scales[4];
            const int32x4_t a = qwen_iq1_s_partial(w, v, scales);
            const int32x4_t b = qwen_iq1_s_partial(w + 8, v, scales + 1);
            const int32x4_t c = qwen_iq1_s_partial(w + 16, v, scales + 2);
            const int32x4_t d = qwen_iq1_s_partial(w + 24, v, scales + 3);
            const int32x4_t dots = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
            const float32x4_t sc = vmulq_n_f32(vcvt_f32_f16(vld1_f16(scales)), v->d);
            sum = vfmaq_f32(sum, sc, vcvtq_n_f32_s32(dots, 3));
        }
        vst1q_f32(dst + r, sum);
    }
    for (int r = full; r < nr; ++r) dst[r] = qwen_iq1_s_dot(8, x + r * 8, y);
}

// Two tokens selected this expert. Inlining both calls with the same weight
// pointer lets Clang reuse the grid lookup and scale extraction across SDOTs.
void qwen_iq1_s_shared(int nr, float *dst0, float *dst1, const void *vx, const void *vy0, const void *vy1) {
    const block_iq1_s *__restrict x = (const block_iq1_s *)vx;
    const block_q8_K *__restrict y0 = (const block_q8_K *)vy0;
    const block_q8_K *__restrict y1 = (const block_q8_K *)vy1;
    dispatch_once_f(&qwen_iq1m_once, NULL, qwen_iq1m_init);
    for (int r = 0; r < nr; ++r) {
        float32x2_t sum = vdup_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < 8; ++i) {
            const block_iq1_s *w = x + r * 8 + i;
            float16_t scale;
            const int32x4_t a = qwen_iq1_s_partial(w, y0 + i, &scale);
            const int32x4_t b = qwen_iq1_s_partial(w, y1 + i, &scale);
            const int32x4_t p = vpaddq_s32(a, b);
            const int32x2_t dots = vpadd_s32(vget_low_s32(p), vget_high_s32(p));
            const float32x2_t factors = {y0[i].d, y1[i].d};
            const float32x2_t sc = vmul_n_f32(factors, (float)scale);
            sum = vfma_f32(sum, sc, vcvt_n_f32_s32(dots, 3));
        }
        dst0[r] = vget_lane_f32(sum, 0);
        dst1[r] = vget_lane_f32(sum, 1);
    }
}

static inline __attribute__((always_inline)) int32x4_t qwen_iq1_m_partial(const block_iq1_m *x,
                                                                          const block_q8_K *y,
                                                                          float16_t *scale) {
    const uint8x16_t idx0 = {0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3};
    const uint8x16_t idx1 = {4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7};
    const int8_t *v = y->qs;
    const uint8x16_t high = vld1q_u8(x->qh);
    const uint8x16x2_t h = vzipq_u8(vandq_u8(high, vdupq_n_u8(15)), vshrq_n_u8(high, 4));
    const uint8x16x2_t q0 = vzipq_u8(vld1q_u8(x->qs), h.val[0]);
    const uint8x16x2_t q1 = vzipq_u8(vld1q_u8(x->qs + 16), h.val[1]);
    const int16x4_t p0 = qwen_iq1m_dot64(vreinterpretq_u16_u8(q0.val[0]), v);
    const int16x4_t p1 = qwen_iq1m_dot64(vreinterpretq_u16_u8(q0.val[1]), v + 64);
    const int16x4_t p2 = qwen_iq1m_dot64(vreinterpretq_u16_u8(q1.val[0]), v + 128);
    const int16x4_t p3 = qwen_iq1m_dot64(vreinterpretq_u16_u8(q1.val[1]), v + 192);
    uint64_t raw;
    memcpy(&raw, x->scales, sizeof raw);
    const uint8x16_t sc = vreinterpretq_u8_u64(vdupq_n_u64(raw));
    const int16x8_t lo = qwen_iq1m_scales(sc, idx0);
    const int16x8_t hi = qwen_iq1m_scales(sc, idx1);
    const int32x4_t a = vmlal_s16(vmull_s16(p0, vget_low_s16(lo)), p1, vget_high_s16(lo));
    const int32x4_t b = vmlal_s16(vmull_s16(p2, vget_low_s16(hi)), p3, vget_high_s16(hi));
    const uint16_t bits = (uint16_t)(((raw & 0xf000f000f000f000ULL) * 0x1001001001ULL) >> 48);
    memcpy(scale, &bits, sizeof *scale);
    return vaddq_s32(a, b);
}

// One activation vector, 2 output rows in parallel.
void qwen_iq1_m_rows(int nr, float *dst, const void *vx, const void *vy) {
    const block_iq1_m *__restrict x = (const block_iq1_m *)vx;
    const block_q8_K *__restrict y = (const block_q8_K *)vy;
    dispatch_once_f(&qwen_iq1m_once, NULL, qwen_iq1m_init);
    const int full = nr & ~1;
    for (int r = 0; r < full; r += 2) {
        float32x2_t sum = vdup_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < 8; ++i) {
            const block_iq1_m *w = x + r * 8 + i;
            const block_q8_K *v = y + i;
            float16_t scales[2];
            const int32x4_t a = qwen_iq1_m_partial(w, v, scales);
            const int32x4_t b = qwen_iq1_m_partial(w + 8, v, scales + 1);
            const int32x4_t ab = vpaddq_s32(a, b);
            const int32x2_t dots = vpadd_s32(vget_low_s32(ab), vget_high_s32(ab));
            const float32x2_t weights = {(float)scales[0], (float)scales[1]};
            const float32x2_t sc = vmul_n_f32(weights, v->d);
            sum = vfma_f32(sum, sc, vcvt_n_f32_s32(dots, 3));
        }
        vst1_f32(dst + r, sum);
    }
    for (int r = full; r < nr; ++r) dst[r] = qwen_iq1_m_dot(8, x + r * 8, y);
}

// Two tokens selected this expert. Inlining both calls with the same weight
// pointer lets Clang reuse the grid lookup and scale extraction across SDOTs.
void qwen_iq1_m_shared(int nr, float *dst0, float *dst1, const void *vx, const void *vy0, const void *vy1) {
    const block_iq1_m *__restrict x = (const block_iq1_m *)vx;
    const block_q8_K *__restrict y0 = (const block_q8_K *)vy0;
    const block_q8_K *__restrict y1 = (const block_q8_K *)vy1;
    dispatch_once_f(&qwen_iq1m_once, NULL, qwen_iq1m_init);
    for (int r = 0; r < nr; ++r) {
        float32x2_t sum = vdup_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < 8; ++i) {
            const block_iq1_m *w = x + r * 8 + i;
            float16_t scale;
            const int32x4_t a = qwen_iq1_m_partial(w, y0 + i, &scale);
            const int32x4_t b = qwen_iq1_m_partial(w, y1 + i, &scale);
            const int32x4_t p = vpaddq_s32(a, b);
            const int32x2_t dots = vpadd_s32(vget_low_s32(p), vget_high_s32(p));
            const float32x2_t factors = {y0[i].d, y1[i].d};
            const float32x2_t sc = vmul_n_f32(factors, (float)scale);
            sum = vfma_f32(sum, sc, vcvt_n_f32_s32(dots, 3));
        }
        dst0[r] = vget_lane_f32(sum, 0);
        dst1[r] = vget_lane_f32(sum, 1);
    }
}
