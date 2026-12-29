#pragma once
// Include once from ggml-cpu/arch/arm/quants.c under QWEN_SIM_EXPERT_DOT.
// One expert, contiguous weight rows, one shared Q8_K activation vector.
#include "IQ2.h"

void qwen_iq2_rows(int nb, int nr, float *dst, const void *vx, const void *vy);

// b13721 ksigns64 expanded from 0/-1 masks to +1/-1 multipliers. The
// eighth sign enforces even parity. This 1 KiB constant replaces two
// sign instructions per vector with MUL, including for INT8_MIN inputs.
#define QWEN_PM_BYTE(x, j) (((x) >> (j) & 1 ? 255ULL : 1ULL) << (8 * (j)))
#define QWEN_PM(x) (QWEN_PM_BYTE(x, 0) | QWEN_PM_BYTE(x, 1) | QWEN_PM_BYTE(x, 2) | QWEN_PM_BYTE(x, 3) | \
                    QWEN_PM_BYTE(x, 4) | QWEN_PM_BYTE(x, 5) | QWEN_PM_BYTE(x, 6) | \
                    QWEN_PM_BYTE(__builtin_parity(x), 0) << 56)
#define QWEN_PM8(i) QWEN_PM(i), QWEN_PM(i+1), QWEN_PM(i+2), QWEN_PM(i+3), \
                    QWEN_PM(i+4), QWEN_PM(i+5), QWEN_PM(i+6), QWEN_PM(i+7)
static const uint64_t qwen_iq2_pm[128] = {
    QWEN_PM8(0), QWEN_PM8(8), QWEN_PM8(16), QWEN_PM8(24), QWEN_PM8(32), QWEN_PM8(40), QWEN_PM8(48), QWEN_PM8(56),
    QWEN_PM8(64), QWEN_PM8(72), QWEN_PM8(80), QWEN_PM8(88), QWEN_PM8(96), QWEN_PM8(104), QWEN_PM8(112), QWEN_PM8(120)
};
#undef QWEN_PM8
#undef QWEN_PM
#undef QWEN_PM_BYTE

static inline int32x4_t qwen_iq2_rows32(uint64_t ids, const int8_t *y) {
    const int8x16_t a = vcombine_s8(vcreate_s8(iq2xxs_grid[(uint8_t)ids]),
                                     vcreate_s8(iq2xxs_grid[(uint8_t)(ids >> 8)]));
    const int8x16_t b = vcombine_s8(vcreate_s8(iq2xxs_grid[(uint8_t)(ids >> 16)]),
                                     vcreate_s8(iq2xxs_grid[(uint8_t)(ids >> 24)]));
    const int8x16_t sa = vcombine_s8(vcreate_s8(qwen_iq2_pm[(ids >> 32) & 127]),
                                      vcreate_s8(qwen_iq2_pm[(ids >> 39) & 127]));
    const int8x16_t sb = vcombine_s8(vcreate_s8(qwen_iq2_pm[(ids >> 46) & 127]),
                                      vcreate_s8(qwen_iq2_pm[(ids >> 53) & 127]));
    const int32x4_t lo = vdotq_s32(vdupq_n_s32(0), vmulq_s8(a, sa), vld1q_s8(y));
    return vdotq_s32(lo, vmulq_s8(b, sb), vld1q_s8(y + 16));
}

static inline int32x4_t qwen_iq2_rows64(uint8x16_t x, const int8_t *y) {
    const uint64_t a = vgetq_lane_u64(vreinterpretq_u64_u8(x), 0);
    const uint64_t b = vgetq_lane_u64(vreinterpretq_u64_u8(x), 1);
    return vpaddq_s32(qwen_iq2_rows32(a, y), qwen_iq2_rows32(b, y + 32));
}

static inline __attribute__((always_inline)) int32x4_t qwen_iq2_row_partial(const block_iq2_xxs *x,
                                                                            const block_q8_K *y) {
    const uint8x16_t q0 = vreinterpretq_u8_u16(vld1q_u16(x->qs));
    const uint8x16_t q1 = vreinterpretq_u8_u16(vld1q_u16(x->qs + 8));
    const uint8x16_t q2 = vreinterpretq_u8_u16(vld1q_u16(x->qs + 16));
    const uint8x16_t q3 = vreinterpretq_u8_u16(vld1q_u16(x->qs + 24));
    const int32x4_t a = qwen_iq2_rows64(q0, y->qs);
    const int32x4_t b = qwen_iq2_rows64(q1, y->qs + 64);
    const int32x4_t c = qwen_iq2_rows64(q2, y->qs + 128);
    const int32x4_t d = qwen_iq2_rows64(q3, y->qs + 192);
    const uint32x4_t ab = vuzp2q_u32(vreinterpretq_u32_u8(q0), vreinterpretq_u32_u8(q1));
    const uint32x4_t cd = vuzp2q_u32(vreinterpretq_u32_u8(q2), vreinterpretq_u32_u8(q3));
    const int32x4_t s0 = vreinterpretq_s32_u32(vorrq_u32(vshrq_n_u32(ab, 27), vdupq_n_u32(1)));
    const int32x4_t s1 = vreinterpretq_s32_u32(vorrq_u32(vshrq_n_u32(cd, 27), vdupq_n_u32(1)));
    return vmlaq_s32(vmulq_s32(vpaddq_s32(a, b), s0), vpaddq_s32(c, d), s1);
}


// Load each 32-element group as one 64-bit word. Extract the grid,
// signs and scale directly from it, keeping four independent dot pairs.
static inline __attribute__((always_inline)) int32x4_t qwen_iq2_rows_partial(const block_iq2_xxs *x,
                                                                              const block_q8_K *y) {
    uint64_t q[8];
    memcpy(q, x->qs, sizeof q);
    int32x4_t d[4];
    int32_t scale[8];
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const uint64_t a = q[2*j], b = q[2*j + 1];
        d[j] = vpaddq_s32(qwen_iq2_rows32(a, y->qs + 64*j), qwen_iq2_rows32(b, y->qs + 64*j + 32));
        scale[2*j] = (a >> 59) | 1;
        scale[2*j + 1] = (b >> 59) | 1;
    }
    return vmlaq_s32(vmulq_s32(vpaddq_s32(d[0], d[1]), vld1q_s32(scale)),
                     vpaddq_s32(d[2], d[3]), vld1q_s32(scale + 4));
}

static inline float qwen_iq2_row_scale(const block_iq2_xxs *x, const block_q8_K *y) {
    float16_t scale;
    memcpy(&scale, &x->d, sizeof scale);
    return (float)scale * y->d;
}

// Compile the two common strides separately. Each FP32 lane tracks one row
// in the original block order. As in IQ2.h the final integer conversion
// rounds once, with the exact power-of-two factor 1/2 folded into SCVTF.
static inline __attribute__((always_inline)) void qwen_iq2_four_rows(int nb, int nr, float *__restrict dst,
                                                                     const block_iq2_xxs *__restrict x,
                                                                     const block_q8_K *__restrict y) {
    for (int r = 0; r < nr; r += 4) {
        float32x4_t sum = vdupq_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < nb; ++i) {
            const block_iq2_xxs *w = x + r * nb + i;
            const block_q8_K *v = y + i;
            const int32x4_t a = qwen_iq2_rows_partial(w, v);
            const int32x4_t b = qwen_iq2_rows_partial(w + nb, v);
            const int32x4_t c = qwen_iq2_rows_partial(w + 2 * nb, v);
            const int32x4_t d = qwen_iq2_rows_partial(w + 3 * nb, v);
            const int32x4_t dots = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
            const float32x4_t scales = {qwen_iq2_row_scale(w, v), qwen_iq2_row_scale(w + nb, v),
                                        qwen_iq2_row_scale(w + 2 * nb, v), qwen_iq2_row_scale(w + 3 * nb, v)};
            sum = vfmaq_f32(sum, scales, vcvtq_n_f32_s32(dots, 1));
        }
        vst1q_f32(dst + r, vmulq_n_f32(sum, 0.25f));
    }
}

// nb counts blocks of 256 (2 for down, 8 for gate/up). nr counts output rows.
void qwen_iq2_rows(int nb, int nr, float *dst, const void *vx, const void *vy) {
    const block_iq2_xxs *x = (const block_iq2_xxs *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    int full = nr & ~3;
    if (nb == 2)
        qwen_iq2_four_rows(2, full, dst, x, y);
    else if (nb == 8)
        qwen_iq2_four_rows(8, full, dst, x, y);
    else
        full = 0;
    for (int r = full; r < nr; ++r) dst[r] = qwen_iq2_xxs_dot(nb, x + r * nb, y);
}
