#pragma once
// Include after ggml-common.h on little-endian AArch64 with DOTPROD.
#include "IQ1M.h"

// All 32 inputs share one scale. Use two SDOTs per accumulator.
static inline int32x4_t qwen_iq1s_dot32(uint64_t ix, const int8_t *y) {
    const int32x4_t lo = qwen_iq1m_dot16((uint16_t) ix, (uint16_t) (ix >> 16), y);
    const int8x16_t w = vcombine_s8(qwen_iq1m_grid[(uint16_t) (ix >> 32)],
                                    qwen_iq1m_grid[(uint16_t) (ix >> 48)]);
    return vdotq_s32(lo, w, vld1q_s8(y + 16));
}

static inline int32x4_t qwen_iq1s_dot64(uint8x16_t ix, const int8_t *y) {
    uint64_t a = vgetq_lane_u64(vreinterpretq_u64_u8(ix), 0);
    uint64_t b = vgetq_lane_u64(vreinterpretq_u64_u8(ix), 1);
    // Force two register transfers for eight indices, as in IQ1_M.
    __asm__("" : "+r"(a), "+r"(b));
    return vpaddq_s32(qwen_iq1s_dot32(a, y), qwen_iq1s_dot32(b, y + 32));
}

// nb counts blocks of 256. Share IQ1_M's 32 KiB signed lookup table.
static inline float qwen_iq1_s_dot(int nb, const block_iq1_s *x, const block_q8_K *y) {
    dispatch_once_f(&qwen_iq1m_once, NULL, qwen_iq1m_init);
    float sum = 0;
    for (int i = 0; i < nb; ++i) {
        const uint16x8_t h = vld1q_u16(x[i].qh);
        const uint16x8_t sign = vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(h), 15)),
                                          vdupq_n_u16(0x0808));
        // Each word stores four 3-bit high fields and one shared sign.
        // Place the first pair in bits 0..2 and 8..10, then repeat for the second.
        const uint16x8_t h2 = vshrq_n_u16(h, 6);
        const uint16x8_t first = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h, h, 5), sign);
        const uint16x8_t second = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h2, h2, 5), sign);
        const uint16x8x2_t high = vzipq_u16(first, second);
        const uint8x16x2_t q0 = vzipq_u8(vld1q_u8(x[i].qs), vreinterpretq_u8_u16(high.val[0]));
        const uint8x16x2_t q1 = vzipq_u8(vld1q_u8(x[i].qs + 16), vreinterpretq_u8_u16(high.val[1]));
        const int8_t *v = y[i].qs;
        const int32x4_t p0 = qwen_iq1s_dot64(q0.val[0], v);
        const int32x4_t p1 = qwen_iq1s_dot64(q0.val[1], v + 64);
        const int32x4_t p2 = qwen_iq1s_dot64(q1.val[0], v + 128);
        const int32x4_t p3 = qwen_iq1s_dot64(q1.val[1], v + 192);
        const int16x8_t sc = vreinterpretq_s16_u16(
            vorrq_u16(vandq_u16(vshrq_n_u16(h, 11), vdupq_n_u16(14)), vdupq_n_u16(1)));
        // 32 * 9 * 128 exceeds INT16_MAX. Retain 32 bits through scaling.
        const int32x4_t a = vpaddq_s32(p0, p1);
        const int32x4_t b = vpaddq_s32(p2, p3);
        const int32x4_t lo = vmulq_s32(a, vmovl_s16(vget_low_s16(sc)));
        const int32_t numerator = vaddvq_s32(vmlaq_s32(lo, b, vmovl_high_s16(sc)));
        float16_t scale;
        memcpy(&scale, &x[i].d, sizeof scale);
        // The scaled sum is at most 256 * 9 * 128 * 15, exactly representable
        // in FP32. The final factor 1/8 restores both grid and delta.
        sum += y[i].d * (float)scale * (IQ1S_DELTA * (float)numerator);
    }
    return sum;
}
