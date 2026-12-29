#pragma once
// Include once in b13721 arch/arm/quants.c in the simulator branch. The two
// activation pointers may coincide, but output buffers must be disjoint.
// Each input has nb blocks of 256 elements. Expert rows are contiguous.
#include "IQ2Rows.h"

static inline int8x16_t qwen_iq2_xs_rows16(uint32_t q) {
    const int8x16_t x = vcombine_s8(vcreate_s8(iq2xs_grid[q & 511]),
                                     vcreate_s8(iq2xs_grid[(q >> 16) & 511]));
    const int8x16_t signs = vcombine_s8(vcreate_s8(qwen_iq2_pm[(q >> 9) & 127]),
                                         vcreate_s8(qwen_iq2_pm[q >> 25]));
    return vmulq_s8(x, signs);
}

// One 32-bit load per pair of grid indices. Each SDOT has its own scale.
static inline int32x4_t qwen_iq2_xs_rows64(const uint16_t *x, const int8_t *y) {
    uint32_t v[4];
    memcpy(v, x, sizeof v);
    const int32x4_t z = vdupq_n_s32(0);
    const int32x4_t a = vdotq_s32(z, qwen_iq2_xs_rows16(v[0]), vld1q_s8(y));
    const int32x4_t b = vdotq_s32(z, qwen_iq2_xs_rows16(v[1]), vld1q_s8(y + 16));
    const int32x4_t c = vdotq_s32(z, qwen_iq2_xs_rows16(v[2]), vld1q_s8(y + 32));
    const int32x4_t d = vdotq_s32(z, qwen_iq2_xs_rows16(v[3]), vld1q_s8(y + 48));
    return vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
}

static inline __attribute__((always_inline)) int32x4_t qwen_iq2_xs_partial(const block_iq2_xs *x,
                                                                           const block_q8_K *y) {
    const uint8x8_t s = vld1_u8(x->scales);
    const uint8x8x2_t parts = vzip_u8(vand_u8(s, vdup_n_u8(15)), vshr_n_u8(s, 4));
    const uint8x16_t sc = vorrq_u8(vshlq_n_u8(vcombine_u8(parts.val[0], parts.val[1]), 1), vdupq_n_u8(1));
    const int16x8_t sc0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(sc)));
    const int16x8_t sc1 = vreinterpretq_s16_u16(vmovl_high_u8(sc));
    const int32x4_t a = qwen_iq2_xs_rows64(x->qs, y->qs);
    const int32x4_t b = qwen_iq2_xs_rows64(x->qs + 8, y->qs + 64);
    const int32x4_t c = qwen_iq2_xs_rows64(x->qs + 16, y->qs + 128);
    const int32x4_t d = qwen_iq2_xs_rows64(x->qs + 24, y->qs + 192);
    const int32x4_t lo = vmlaq_s32(vmulq_s32(a, vmovl_s16(vget_low_s16(sc0))), b, vmovl_high_s16(sc0));
    const int32x4_t hi = vmlaq_s32(vmulq_s32(c, vmovl_s16(vget_low_s16(sc1))), d, vmovl_high_s16(sc1));
    return vaddq_s32(lo, hi);
}

// For a single down-projection input, accumulate adjacent output rows
// in separate lanes. Leave the last odd row to the current scalar entry.
void qwen_iq2_xs_rows(int nb, int nr, float *dst, const void *vx, const void *vy);
void qwen_iq2_xs_rows(int nb, int nr, float *dst, const void *vx, const void *vy) {
    const block_iq2_xs *__restrict x = (const block_iq2_xs *)vx;
    const block_q8_K *__restrict y = (const block_q8_K *)vy;
    if (nb != 2) {
        for (int r = 0; r < nr; r++) dst[r] = qwen_iq2_xs_dot(nb, x + nb * r, y);
        return;
    }
    const int full = nr & ~1;
    for (int r = 0; r < full; r += 2) {
        float32x2_t sum = vdup_n_f32(0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < nb; i++) {
            const block_iq2_xs *w = x + r * nb + i;
            const int32x4_t a = qwen_iq2_xs_partial(w, y + i);
            const int32x4_t b = qwen_iq2_xs_partial(w + nb, y + i);
            const int32x4_t p = vpaddq_s32(a, b);
            const int32x2_t dots = vpadd_s32(vget_low_s32(p), vget_high_s32(p));
            float16_t scale0, scale1;
            memcpy(&scale0, &w->d, sizeof scale0);
            memcpy(&scale1, &(w + nb)->d, sizeof scale1);
            const float32x2_t weights = {(float)scale0, (float)scale1};
            const float32x2_t sc = vmul_n_f32(weights, y[i].d);
            sum = vfma_f32(sum, sc, vcvt_f32_s32(dots));
        }
        vst1_f32(dst + r, vmul_n_f32(sum, 0.125f));
    }
    if (nr != full)
        dst[full] = qwen_iq2_xs_dot(nb, x + full * nb, y);
}

// Two inputs routed to one expert. Calling the same inlined partial dot
// with the same weight pointer lets Clang reuse grid, sign and scale loads.
// Keep independent FP32 accumulators in the original block order. XXS
// includes the exact factor 1/2 at SCVTF, matching qwen_iq2_four_rows.

static inline __attribute__((always_inline)) void
qwen_iq2_xxs_shared_impl(int nb, int nr, float *__restrict dst0, float *__restrict dst1,
                         const block_iq2_xxs *__restrict x, const block_q8_K *__restrict y0,
                         const block_q8_K *__restrict y1) {
    for (int r = 0; r < nr; ++r) {
        float32x2_t sum = vdup_n_f32(0);
#pragma clang loop unroll_count(2)
        for (int i = 0; i < nb; i++) {
            const block_iq2_xxs *w = x + r * nb + i;
            const int32x4_t a = qwen_iq2_row_partial(w, y0 + i);
            const int32x4_t b = qwen_iq2_row_partial(w, y1 + i);
            const int32x4_t p = vpaddq_s32(a, b);
            const int32x2_t dots = vpadd_s32(vget_low_s32(p), vget_high_s32(p));
            float16_t scale;
            memcpy(&scale, &w->d, sizeof scale);
            const float32x2_t factors = {y0[i].d, y1[i].d};
            const float32x2_t sc = vmul_n_f32(factors, (float)scale);
            sum = vfma_f32(sum, sc, vcvt_n_f32_s32(dots, 1));
        }
        sum = vmul_n_f32(sum, 0.25f);
        dst0[r] = vget_lane_f32(sum, 0);
        dst1[r] = vget_lane_f32(sum, 1);
    }
}
void qwen_iq2_xxs_shared(int nb, int nr, float *dst0, float *dst1, const void *vx, const void *vy0,
                         const void *vy1);
void qwen_iq2_xxs_shared(int nb, int nr, float *dst0, float *dst1, const void *vx, const void *vy0,
                         const void *vy1) {
    const block_iq2_xxs *x = (const block_iq2_xxs *)vx;
    const block_q8_K *y0 = (const block_q8_K *)vy0;
    const block_q8_K *y1 = (const block_q8_K *)vy1;
    if (nb == 2)
        qwen_iq2_xxs_shared_impl(2, nr, dst0, dst1, x, y0, y1);
    else if (nb == 8)
        qwen_iq2_xxs_shared_impl(8, nr, dst0, dst1, x, y0, y1);
    else {
        for (int r = 0; r < nr; r++) {
            dst0[r] = qwen_iq2_xxs_dot(nb, x + r * nb, y0);
            dst1[r] = qwen_iq2_xxs_dot(nb, x + r * nb, y1);
        }
    }
}

static inline __attribute__((always_inline)) void
qwen_iq2_xs_shared_impl(int nb, int nr, float *__restrict dst0, float *__restrict dst1,
                        const block_iq2_xs *__restrict x, const block_q8_K *__restrict y0,
                        const block_q8_K *__restrict y1) {
    for (int r = 0; r < nr; ++r) {
        float32x2_t sum = vdup_n_f32(0);
#pragma clang loop unroll_count(2)
        for (int i = 0; i < nb; i++) {
            const block_iq2_xs *w = x + r * nb + i;
            const int32x4_t a = qwen_iq2_xs_partial(w, y0 + i);
            const int32x4_t b = qwen_iq2_xs_partial(w, y1 + i);
            const int32x4_t p = vpaddq_s32(a, b);
            const int32x2_t dots = vpadd_s32(vget_low_s32(p), vget_high_s32(p));
            float16_t scale;
            memcpy(&scale, &w->d, sizeof scale);
            const float32x2_t factors = {y0[i].d, y1[i].d};
            const float32x2_t sc = vmul_n_f32(factors, (float)scale);
            sum = vfma_f32(sum, sc, vcvt_f32_s32(dots));
        }
        sum = vmul_n_f32(sum, 0.125f);
        dst0[r] = vget_lane_f32(sum, 0);
        dst1[r] = vget_lane_f32(sum, 1);
    }
}
void qwen_iq2_xs_shared(int nb, int nr, float *dst0, float *dst1, const void *vx, const void *vy0,
                        const void *vy1);
void qwen_iq2_xs_shared(int nb, int nr, float *dst0, float *dst1, const void *vx, const void *vy0,
                        const void *vy1) {
    const block_iq2_xs *x = (const block_iq2_xs *)vx;
    const block_q8_K *y0 = (const block_q8_K *)vy0;
    const block_q8_K *y1 = (const block_q8_K *)vy1;
    if (nb == 2)
        qwen_iq2_xs_shared_impl(2, nr, dst0, dst1, x, y0, y1);
    else {
        for (int r = 0; r < nr; r++) {
            dst0[r] = qwen_iq2_xs_dot(nb, x + r * nb, y0);
            dst1[r] = qwen_iq2_xs_dot(nb, x + r * nb, y1);
        }
    }
}
