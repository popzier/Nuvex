#pragma once

// Included after ggml-common.h. Each helper handles one 256-element block.
// The caller retains the upstream block scales and FP32 accumulation order.
#include <arm_neon.h>
#include <string.h>

static inline int32x4_t qwen_iq1_dot32(const uint8_t * qs, uint16_t h, const int8_t * y) {
    const int8x16_t a = vcombine_s8(
        vcreate_s8(iq1s_grid[qs[0] | ((h << 8) & 0x700)]),
        vcreate_s8(iq1s_grid[qs[1] | ((h << 5) & 0x700)]));
    const int8x16_t b = vcombine_s8(
        vcreate_s8(iq1s_grid[qs[2] | ((h << 2) & 0x700)]),
        vcreate_s8(iq1s_grid[qs[3] | ((h >> 1) & 0x700)]));
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), a, vld1q_s8(y)), b, vld1q_s8(y + 16));
}

static inline int16x4_t qwen_iq1_dot128(const uint8_t * qs, const uint16_t * qh, const int8_t * y) {
    const int32x4_t a = qwen_iq1_dot32(qs,      qh[0], y);
    const int32x4_t b = qwen_iq1_dot32(qs + 4,  qh[1], y + 32);
    const int32x4_t c = qwen_iq1_dot32(qs + 8,  qh[2], y + 64);
    const int32x4_t d = qwen_iq1_dot32(qs + 12, qh[3], y + 96);
    // Each 32-element dot is at most 32 * 128 in magnitude.
    return vmovn_s32(vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d)));
}

static inline float qwen_iq1_s_block(const block_iq1_s * x, const block_q8_K * y) {
    const int16x4_t lo = qwen_iq1_dot128(x->qs,      x->qh,     y->qs);
    const int16x4_t hi = qwen_iq1_dot128(x->qs + 16, x->qh + 4, y->qs + 128);
    const uint16x8_t h = vld1q_u16(x->qh);
    const int16x8_t scale = vreinterpretq_s16_u16(
        vorrq_u16(vandq_u16(vshrq_n_u16(h, 11), vdupq_n_u16(14)), vdupq_n_u16(1)));
    const int16x8_t neg = vshrq_n_s16(vreinterpretq_s16_u16(h), 15);
    const int16x8_t signed_scale = vsubq_s16(veorq_s16(scale, neg), neg);
    const int16x8_t pairs = vpaddq_s16(vld1q_s16(y->bsums), vld1q_s16(y->bsums + 8));

    // Widen before multiplying: 4096 * 15 can exceed INT16_MAX.
    const int32x4_t main = vmlal_s16(vmull_s16(lo, vget_low_s16(scale)), hi, vget_high_s16(scale));
    const int32x4_t bias = vmlal_high_s16(
        vmull_s16(vget_low_s16(pairs), vget_low_s16(signed_scale)), pairs, signed_scale);
    // IQ1S_DELTA = 1/8. The numerator is bounded by 9 * 256 * 128 * 15
    // and fits exactly in FP32, so one final horizontal sum suffices.
    return IQ1S_DELTA * (float) vaddvq_s32(vaddq_s32(vshlq_n_s32(main, 3), bias));
}

static inline int32x4_t qwen_iq2_dot32(const uint8_t * q, uint32_t h, const int8_t * y, const int8_t * signs) {
    const int8x16_t a = vcombine_s8(vcreate_s8(iq2xxs_grid[q[0]]), vcreate_s8(iq2xxs_grid[q[1]]));
    const int8x16_t b = vcombine_s8(vcreate_s8(iq2xxs_grid[q[2]]), vcreate_s8(iq2xxs_grid[q[3]]));
    const int8x16_t sa = vcombine_s8(vld1_s8(signs + 8 * (h & 127)), vld1_s8(signs + 8 * ((h >> 7) & 127)));
    const int8x16_t sb = vcombine_s8(vld1_s8(signs + 8 * ((h >> 14) & 127)), vld1_s8(signs + 8 * ((h >> 21) & 127)));
    const int32x4_t first = vdotq_s32(vdupq_n_s32(0), vmulq_s8(a, sa), vld1q_s8(y));
    return vdotq_s32(first, vmulq_s8(b, sb), vld1q_s8(y + 16));
}

static inline float qwen_iq2_xxs_block(const block_iq2_xxs * x, const block_q8_K * y, const int8_t * signs) {
    // The two lanes match the upstream even/odd FP32 accumulators, including
    // rounding at each addition. Converting the whole sum to int would differ.
    float32x2_t acc = vdup_n_f32(0);
    for (int i = 0; i < QK_K / 64; ++i) {
        uint32_t words[4];
        memcpy(words, x->qs + 8 * i, sizeof(words));
        const uint8_t * q = (const uint8_t *) words;
        const int8_t * v = y->qs + 64 * i;
        const int32x4_t a = qwen_iq2_dot32(q,     words[1], v,      signs);
        const int32x4_t b = qwen_iq2_dot32(q + 8, words[3], v + 32, signs);
        const int32x4_t ab = vpaddq_s32(a, b);
        const int32x2_t dot = vpadd_s32(vget_low_s32(ab), vget_high_s32(ab));
        const uint32x2_t raw = vuzp2_u32(vld1_u32(words), vld1_u32(words + 2));
        const float32x2_t scales = vadd_f32(vcvt_f32_u32(vshr_n_u32(raw, 28)), vdup_n_f32(0.5f));
        acc = vfma_f32(acc, vcvt_f32_s32(dot), scales);
    }
    return vpadds_f32(acc);
}
