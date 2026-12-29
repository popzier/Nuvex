#pragma once
// Include after ggml-common.h on little-endian AArch64 with DOTPROD.
// Both row functions accept a count of 256-element blocks and return
// the fully scaled result, including the final factor from quants.c.
#include <arm_neon.h>
#include <string.h>

// ksigns64 contains 0x00 or 0xff per byte. Apply the sign to the
// weights (at most 43), so even INT8_MIN activations stay exact.
static inline int8x16_t qwen_iq2_sign(int8x16_t v, int8x16_t signs) {
    return vsubq_s8(veorq_s8(v, signs), signs);
}

static inline int8x16_t qwen_iq2_xs16(uint32_t q) {
    const int8x16_t x = vcombine_s8(vcreate_s8(iq2xs_grid[q & 511]),
                                     vcreate_s8(iq2xs_grid[(q >> 16) & 511]));
    const int8x16_t signs = vcombine_s8(vcreate_s8(ksigns64[(q >> 9) & 127]),
                                         vcreate_s8(ksigns64[q >> 25]));
    return qwen_iq2_sign(x, signs);
}

// One 32-bit load per pair of grid indices. Each SDOT has its own scale.
static inline int32x4_t qwen_iq2_xs64(const uint16_t *x, const int8_t *y) {
    uint32_t v[4];
    memcpy(v, x, sizeof v);
    const int32x4_t z = vdupq_n_s32(0);
    const int32x4_t a = vdotq_s32(z, qwen_iq2_xs16(v[0]), vld1q_s8(y));
    const int32x4_t b = vdotq_s32(z, qwen_iq2_xs16(v[1]), vld1q_s8(y + 16));
    const int32x4_t c = vdotq_s32(z, qwen_iq2_xs16(v[2]), vld1q_s8(y + 32));
    const int32x4_t d = vdotq_s32(z, qwen_iq2_xs16(v[3]), vld1q_s8(y + 48));
    return vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
}

static inline float qwen_iq2_xs_dot(int nb, const block_iq2_xs *x, const block_q8_K *y) {
    float sum = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8x8_t s = vld1_u8(x[i].scales);
        const uint8x8x2_t parts = vzip_u8(vand_u8(s, vdup_n_u8(15)), vshr_n_u8(s, 4));
        const uint8x16_t sc = vorrq_u8(vshlq_n_u8(vcombine_u8(parts.val[0], parts.val[1]), 1), vdupq_n_u8(1));
        const int16x8_t sc0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(sc)));
        const int16x8_t sc1 = vreinterpretq_s16_u16(vmovl_high_u8(sc));
        const int32x4_t a = qwen_iq2_xs64(x[i].qs,      y[i].qs);
        const int32x4_t b = qwen_iq2_xs64(x[i].qs + 8,  y[i].qs + 64);
        const int32x4_t c = qwen_iq2_xs64(x[i].qs + 16, y[i].qs + 128);
        const int32x4_t d = qwen_iq2_xs64(x[i].qs + 24, y[i].qs + 192);
        const int32x4_t lo = vmlaq_s32(vmulq_s32(a, vmovl_s16(vget_low_s16(sc0))), b, vmovl_high_s16(sc0));
        const int32x4_t hi = vmlaq_s32(vmulq_s32(c, vmovl_s16(vget_low_s16(sc1))), d, vmovl_high_s16(sc1));
        float16_t scale;
        memcpy(&scale, &x[i].d, sizeof scale);
        sum += (float)scale * y[i].d * (float)vaddvq_s32(vaddq_s32(lo, hi));
    }
    return 0.125f * sum;
}

// Each 64-bit word holds four byte indices, four 7-bit signs and a scale.
static inline int32x4_t qwen_iq2_xxs32(uint64_t ids, const int8_t *y) {
    const int8x16_t a = vcombine_s8(vcreate_s8(iq2xxs_grid[(uint8_t)ids]),
                                     vcreate_s8(iq2xxs_grid[(uint8_t)(ids >> 8)]));
    const int8x16_t b = vcombine_s8(vcreate_s8(iq2xxs_grid[(uint8_t)(ids >> 16)]),
                                     vcreate_s8(iq2xxs_grid[(uint8_t)(ids >> 24)]));
    const int8x16_t sa = vcombine_s8(vcreate_s8(ksigns64[(ids >> 32) & 127]),
                                      vcreate_s8(ksigns64[(ids >> 39) & 127]));
    const int8x16_t sb = vcombine_s8(vcreate_s8(ksigns64[(ids >> 46) & 127]),
                                      vcreate_s8(ksigns64[(ids >> 53) & 127]));
    const int32x4_t lo = vdotq_s32(vdupq_n_s32(0), qwen_iq2_sign(a, sa), vld1q_s8(y));
    return vdotq_s32(lo, qwen_iq2_sign(b, sb), vld1q_s8(y + 16));
}

static inline int32x4_t qwen_iq2_xxs64(uint8x16_t x, const int8_t *y) {
    const uint64_t a = vgetq_lane_u64(vreinterpretq_u64_u8(x), 0);
    const uint64_t b = vgetq_lane_u64(vreinterpretq_u64_u8(x), 1);
    return vpaddq_s32(qwen_iq2_xxs32(a, y), qwen_iq2_xxs32(b, y + 32));
}

static inline float qwen_iq2_xxs_dot(int nb, const block_iq2_xxs *x, const block_q8_K *y) {
    float sum = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8x16_t q0 = vreinterpretq_u8_u16(vld1q_u16(x[i].qs));
        const uint8x16_t q1 = vreinterpretq_u8_u16(vld1q_u16(x[i].qs + 8));
        const uint8x16_t q2 = vreinterpretq_u8_u16(vld1q_u16(x[i].qs + 16));
        const uint8x16_t q3 = vreinterpretq_u8_u16(vld1q_u16(x[i].qs + 24));
        const int32x4_t a = qwen_iq2_xxs64(q0, y[i].qs);
        const int32x4_t b = qwen_iq2_xxs64(q1, y[i].qs + 64);
        const int32x4_t c = qwen_iq2_xxs64(q2, y[i].qs + 128);
        const int32x4_t d = qwen_iq2_xxs64(q3, y[i].qs + 192);
        // Replace bit 27 with 1 to get 2 * scale + 1.
        const uint32x4_t ab = vuzp2q_u32(vreinterpretq_u32_u8(q0), vreinterpretq_u32_u8(q1));
        const uint32x4_t cd = vuzp2q_u32(vreinterpretq_u32_u8(q2), vreinterpretq_u32_u8(q3));
        const int32x4_t s0 = vreinterpretq_s32_u32(vorrq_u32(vshrq_n_u32(ab, 27), vdupq_n_u32(1)));
        const int32x4_t s1 = vreinterpretq_s32_u32(vorrq_u32(vshrq_n_u32(cd, 27), vdupq_n_u32(1)));
        const int32x4_t dots = vmlaq_s32(vmulq_s32(vpaddq_s32(a, b), s0), vpaddq_s32(c, d), s1);
        float16_t scale;
        memcpy(&scale, &x[i].d, sizeof scale);
        // For b13721, max sum of eight magnitudes in iq2xxs_grid is 203.
        // Each upstream even/odd FP32 accumulator times two is bounded by
        // 16 * 203 * 128 * 31 < 2^24. Only their final addition can round.
        // Converting the full numerator once gives the same rounding.
        sum += (float)scale * y[i].d * (0.5f * (float)vaddvq_s32(dots));
    }
    return 0.25f * sum;
}
