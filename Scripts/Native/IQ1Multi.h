#pragma once
#include "IQ1Rows.h"

// One expert selected by 3 or 4 slots. Keep the slot order and reuse
// the same weight address across all dots, including repeated inputs.
// Each FP32 lane follows the original eight serial block FMAs.
void qwen_iq1_s_multi(int nr, int count, float *const dst[], const void *vx, const void *const vy[]);

static inline __attribute__((always_inline)) void qwen_iq1_s_same(
        int nr, int count, float *const dst[], const void *vx, const void *const vy[]) {
    const block_iq1_s *x = (const block_iq1_s *)vx;
    const block_q8_K *y0 = (const block_q8_K *)vy[0];
    const block_q8_K *y1 = (const block_q8_K *)vy[1];
    const block_q8_K *y2 = (const block_q8_K *)vy[2];
    const block_q8_K *y3 = count == 4 ? (const block_q8_K *)vy[3] : y2;
    for (int r = 0; r < nr; ++r) {
        float32x4_t sum = vdupq_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < 8; ++i) {
            const block_iq1_s *w = x + r * 8 + i;
            float16_t scale;
            const uint16x8_t h = vld1q_u16(w->qh);
            const uint16x8_t sign =
                vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(h), 15)), vdupq_n_u16(0x0808));
            // Each word stores four 3-bit high fields and one shared sign.
            // Place the first pair in bits 0..2 and 8..10, then repeat for the second.
            const uint16x8_t h2 = vshrq_n_u16(h, 6);
            const uint16x8_t first = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h, h, 5), sign);
            const uint16x8_t second = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h2, h2, 5), sign);
            const uint16x8x2_t high = vzipq_u16(first, second);
            const uint8x16x2_t q0 = vzipq_u8(vld1q_u8(w->qs), vreinterpretq_u8_u16(high.val[0]));
            const uint8x16x2_t q1 = vzipq_u8(vld1q_u8(w->qs + 16), vreinterpretq_u8_u16(high.val[1]));
            const int16x8_t sc =
                vreinterpretq_s16_u16(vorrq_u16(vandq_u16(vshrq_n_u16(h, 11), vdupq_n_u16(14)), vdupq_n_u16(1)));
            // 32 * 9 * 128 exceeds INT16_MAX. Retain 32 bits through scaling.
            memcpy(&scale, &w->d, sizeof scale);
            const int32x4_t lo = vmovl_s16(vget_low_s16(sc));
            const int32x4_t hi = vmovl_high_s16(sc);
            const int8_t *in[4] = {y0[i].qs, y1[i].qs, y2[i].qs, y3[i].qs};
            const uint8x16_t indices[4] = {q0.val[0],q0.val[1],q1.val[0],q1.val[1]};
            int32x4_t p[4][4];
#pragma clang loop unroll(full)
            for (int k=0; k<4; ++k) {
#pragma clang loop unroll(full)
                for (int t=0; t<count; ++t) p[k][t] = qwen_iq1s_dot64(indices[k], in[t]+64*k);
            }
            int32x4_t reduced[4];
#pragma clang loop unroll(full)
            for (int t=0; t<count; ++t) {
                const int32x4_t pl = vpaddq_s32(p[0][t],p[1][t]);
                const int32x4_t ph = vpaddq_s32(p[2][t],p[3][t]);
                reduced[t] = vmlaq_s32(vmulq_s32(pl,lo),ph,hi);
            }
            const int32x4_t dots = vpaddq_s32(vpaddq_s32(reduced[0],reduced[1]),vpaddq_s32(reduced[2], count==4?reduced[3]:reduced[2]));
            const float32x4_t factors = {y0[i].d, y1[i].d, y2[i].d, y3[i].d};
            sum = vfmaq_f32(sum, vmulq_n_f32(factors, (float)scale), vcvtq_n_f32_s32(dots, 3));
        }
        dst[0][r] = vgetq_lane_f32(sum, 0);
        dst[1][r] = vgetq_lane_f32(sum, 1);
        dst[2][r] = vgetq_lane_f32(sum, 2);
        if (count == 4) dst[3][r] = vgetq_lane_f32(sum, 3);
    }
}

void qwen_iq1_s_multi(int nr, int count, float *const dst[], const void *vx, const void *const vy[]) {
    dispatch_once_f(&qwen_iq1m_once, NULL, qwen_iq1m_init);
    if (count == 3) qwen_iq1_s_same(nr, 3, dst, vx, vy);
    if (count == 4) qwen_iq1_s_same(nr, 4, dst, vx, vy);
}

// One expert selected by 3 or 4 slots. Keep the slot order and reuse
// the same weight address across all dots, including repeated inputs.
// Each FP32 lane follows the original eight serial block FMAs.
void qwen_iq1_m_multi(int nr, int count, float *const dst[], const void *vx, const void *const vy[]);

static inline __attribute__((always_inline)) void qwen_iq1_m_same(
        int nr, int count, float *const dst[], const void *vx, const void *const vy[]) {
    const block_iq1_m *x = (const block_iq1_m *)vx;
    const block_q8_K *y0 = (const block_q8_K *)vy[0];
    const block_q8_K *y1 = (const block_q8_K *)vy[1];
    const block_q8_K *y2 = (const block_q8_K *)vy[2];
    const block_q8_K *y3 = count == 4 ? (const block_q8_K *)vy[3] : y2;
    for (int r = 0; r < nr; ++r) {
        float32x4_t sum = vdupq_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < 8; ++i) {
            const block_iq1_m *w = x + r * 8 + i;
            float16_t scale;
            const uint8x16_t idx0 = {0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3};
            const uint8x16_t idx1 = {4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7};
            const uint8x16_t high = vld1q_u8(w->qh);
            const uint8x16x2_t h = vzipq_u8(vandq_u8(high, vdupq_n_u8(15)), vshrq_n_u8(high, 4));
            const uint8x16x2_t q0 = vzipq_u8(vld1q_u8(w->qs), h.val[0]);
            const uint8x16x2_t q1 = vzipq_u8(vld1q_u8(w->qs + 16), h.val[1]);
            uint64_t raw;
            memcpy(&raw, w->scales, sizeof raw);
            const uint8x16_t sc = vreinterpretq_u8_u64(vdupq_n_u64(raw));
            const int16x8_t lo = qwen_iq1m_scales(sc, idx0);
            const int16x8_t hi = qwen_iq1m_scales(sc, idx1);
            const uint16_t bits = (uint16_t)(((raw & 0xf000f000f000f000ULL) * 0x1001001001ULL) >> 48);
            memcpy(&scale, &bits, sizeof scale);
            const int8_t *in[4] = {y0[i].qs, y1[i].qs, y2[i].qs, y3[i].qs};
            const uint8x16_t indices[4] = {q0.val[0],q0.val[1],q1.val[0],q1.val[1]};
            int16x4_t p[4][4];
#pragma clang loop unroll(full)
            for (int k=0; k<4; ++k) {
#pragma clang loop unroll(full)
                for (int t=0; t<count; ++t) p[k][t] = qwen_iq1m_dot64(vreinterpretq_u16_u8(indices[k]), in[t]+64*k);
            }
            int32x4_t reduced[4];
#pragma clang loop unroll(full)
            for (int t=0; t<count; ++t) {
                const int32x4_t pl = vmlal_s16(vmull_s16(p[0][t],vget_low_s16(lo)),p[1][t],vget_high_s16(lo));
                const int32x4_t ph = vmlal_s16(vmull_s16(p[2][t],vget_low_s16(hi)),p[3][t],vget_high_s16(hi));
                reduced[t] = vaddq_s32(pl,ph);
            }
            const int32x4_t dots = vpaddq_s32(vpaddq_s32(reduced[0],reduced[1]),vpaddq_s32(reduced[2], count==4?reduced[3]:reduced[2]));
            const float32x4_t factors = {y0[i].d, y1[i].d, y2[i].d, y3[i].d};
            sum = vfmaq_f32(sum, vmulq_n_f32(factors, (float)scale), vcvtq_n_f32_s32(dots, 3));
        }
        dst[0][r] = vgetq_lane_f32(sum, 0);
        dst[1][r] = vgetq_lane_f32(sum, 1);
        dst[2][r] = vgetq_lane_f32(sum, 2);
        if (count == 4) dst[3][r] = vgetq_lane_f32(sum, 3);
    }
}

void qwen_iq1_m_multi(int nr, int count, float *const dst[], const void *vx, const void *const vy[]) {
    dispatch_once_f(&qwen_iq1m_once, NULL, qwen_iq1m_init);
    if (count == 3) qwen_iq1_m_same(nr, 3, dst, vx, vy);
    if (count == 4) qwen_iq1_m_same(nr, 4, dst, vx, vy);
}
