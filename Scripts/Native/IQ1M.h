#pragma once
// Include after ggml-common.h on little-endian AArch64 with DOTPROD.
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <string.h>

// Each nibble supplies 3 high index bits and one sign. Fold the ±1/8
// adjustment into the grid, keeping 8 * weight as an exact signed byte.
static int8x8_t qwen_iq1m_grid[2 * NGRID_IQ1S];
static dispatch_once_t qwen_iq1m_once;

static void qwen_iq1m_init(void *unused) {
    (void)unused;
    for (int i = 0; i < NGRID_IQ1S; ++i) {
        const int8x8_t scaled = vshl_n_s8(vcreate_s8(iq1s_grid[i]), 3);
        qwen_iq1m_grid[i] = vadd_s8(scaled, vdup_n_s8(1));
        qwen_iq1m_grid[i + NGRID_IQ1S] = vsub_s8(scaled, vdup_n_s8(1));
    }
}

static inline int32x4_t qwen_iq1m_dot16(uint16_t lo, uint16_t hi, const int8_t *y) {
    const int8x16_t w = vcombine_s8(qwen_iq1m_grid[lo], qwen_iq1m_grid[hi]);
    return vdotq_s32(vdupq_n_s32(0), w, vld1q_s8(y));
}

static inline int16x4_t qwen_iq1m_dot64(uint16x8_t ix, const int8_t *y) {
    // Extract four indices per transfer. Keep the two words in general
    // registers so Clang uses bitfield extracts instead of eight UMOVs.
    uint64_t src0 = vgetq_lane_u64(vreinterpretq_u64_u16(ix), 0);
    uint64_t src1 = vgetq_lane_u64(vreinterpretq_u64_u16(ix), 1);
    __asm__("" : "+r"(src0), "+r"(src1));
    const int32x4_t a = qwen_iq1m_dot16((uint16_t) src0, (uint16_t) (src0 >> 16), y);
    const int32x4_t b = qwen_iq1m_dot16((uint16_t) (src0 >> 32), (uint16_t) (src0 >> 48), y + 16);
    const int32x4_t c = qwen_iq1m_dot16((uint16_t) src1, (uint16_t) (src1 >> 16), y + 32);
    const int32x4_t d = qwen_iq1m_dot16((uint16_t) (src1 >> 32), (uint16_t) (src1 >> 48), y + 48);
    // 16 * 9 * 128 = 18432 fits in each narrow lane.
    return vmovn_s32(vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d)));
}

static inline int16x8_t qwen_iq1m_scales(uint8x16_t sc, uint8x16_t idx) {
    // Four odd multipliers, 2 * field + 1, in each 16-bit word.
    const int16x8_t shifts = {1,-2,-5,-8,1,-2,-5,-8};
    const uint16x8_t bits = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(sc, idx)), shifts);
    return vreinterpretq_s16_u16(vorrq_u16(vandq_u16(bits, vdupq_n_u16(14)), vdupq_n_u16(1)));
}

// nb counts 256-element blocks. The shared 32 KiB grid is initialized once.
static inline float qwen_iq1_m_dot(int nb, const block_iq1_m *x, const block_q8_K *y) {
    dispatch_once_f(&qwen_iq1m_once, NULL, qwen_iq1m_init);
    const uint8x16_t idx0 = {0,1,0,1,0,1,0,1,2,3,2,3,2,3,2,3};
    const uint8x16_t idx1 = {4,5,4,5,4,5,4,5,6,7,6,7,6,7,6,7};
    float sum = 0;
    for (int i = 0; i < nb; ++i) {
        const int8_t *v = y[i].qs;
        const uint8x16_t high = vld1q_u8(x[i].qh);
        const uint8x16x2_t h = vzipq_u8(vandq_u8(high, vdupq_n_u8(15)), vshrq_n_u8(high, 4));
        const uint8x16x2_t q0 = vzipq_u8(vld1q_u8(x[i].qs), h.val[0]);
        const uint8x16x2_t q1 = vzipq_u8(vld1q_u8(x[i].qs + 16), h.val[1]);
        const int16x4_t p0 = qwen_iq1m_dot64(vreinterpretq_u16_u8(q0.val[0]), v);
        const int16x4_t p1 = qwen_iq1m_dot64(vreinterpretq_u16_u8(q0.val[1]), v + 64);
        const int16x4_t p2 = qwen_iq1m_dot64(vreinterpretq_u16_u8(q1.val[0]), v + 128);
        const int16x4_t p3 = qwen_iq1m_dot64(vreinterpretq_u16_u8(q1.val[1]), v + 192);
        uint64_t raw;
        memcpy(&raw, x[i].scales, sizeof raw);
        const uint8x16_t sc = vreinterpretq_u8_u64(vdupq_n_u64(raw));
        const int16x8_t lo = qwen_iq1m_scales(sc, idx0);
        const int16x8_t hi = qwen_iq1m_scales(sc, idx1);
        const int32x4_t a = vmlal_s16(vmull_s16(p0, vget_low_s16(lo)), p1, vget_high_s16(lo));
        const int32x4_t b = vmlal_s16(vmull_s16(p2, vget_low_s16(hi)), p3, vget_high_s16(hi));
        const int32_t numerator = vaddvq_s32(vaddq_s32(a, b));
        // Each 16-bit word contributes its top nibble to the FP16 scale.
        // Multiplication shifts by 0, 12, 24 and 36, gathering them in bits 48..63.
        const uint16_t bits = (uint16_t)(((raw & 0xf000f000f000f000ULL) * 0x1001001001ULL) >> 48);
        float16_t scale;
        memcpy(&scale, &bits, sizeof bits);
        // 9 * 128 * 256 * 15 < 2^24. Dividing the integer numerator
        // by eight here reproduces the upstream delta term exactly.
        sum += y[i].d * (float)scale * (IQ1M_DELTA * (float)numerator);
    }
    return sum;
}
