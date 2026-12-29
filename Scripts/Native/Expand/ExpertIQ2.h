#pragma once
// Include after IQ2Multi.h in b13721 arch/arm/quants.c. Inputs and the
// 64-byte-aligned packed tile must not overlap. Destinations are disjoint.
// One block encodes 256 original weights without re-quantizing any value.
#include <arm_neon.h>
#include <string.h>
#include <stdint.h>

typedef struct {
    uint8_t q[128];
    uint8_t scales[8];
    uint16_t d;
    uint8_t spare[6];
} qwen_cached_iq2;
#if defined(__cplusplus)
static_assert(sizeof(qwen_cached_iq2) == 144, "IQ2 cache stride");
#else
_Static_assert(sizeof(qwen_cached_iq2) == 144, "IQ2 cache stride");
#endif

// b13721 uses only +/-8, +/-25, +/-43. Their high nibbles are distinct:
// 0,1,2,13,14,15. VSRI puts the first vector in the low half of each byte.
static inline int8x16_t qwen_iq2_xxs_pair(uint32_t grid, uint32_t signs) {
    const int8x16_t w = vcombine_s8(vcreate_s8(iq2xxs_grid[grid & 255]),
                                     vcreate_s8(iq2xxs_grid[(grid >> 8) & 255]));
    const int8x16_t a = vcombine_s8(vcreate_s8(qwen_iq2_pm[signs & 127]),
                                     vcreate_s8(qwen_iq2_pm[(signs >> 7) & 127]));
    return vmulq_s8(w, a);
}

static inline void qwen_pack_iq2_xxs(int nb, int nr, void *packed, const void *src) {
    qwen_cached_iq2 *__restrict p = (qwen_cached_iq2 *)packed;
    const block_iq2_xxs *__restrict w = (const block_iq2_xxs *)src;
    for (int i = 0; i < nb*nr; ++i) {
        uint64_t ids[8];
        memcpy(ids, w[i].qs, sizeof ids);
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            const uint64_t z = ids[j];
            const uint8x16_t a = vreinterpretq_u8_s8(qwen_iq2_xxs_pair((uint32_t)z, z >> 32));
            const uint8x16_t b = vreinterpretq_u8_s8(qwen_iq2_xxs_pair((uint32_t)(z >> 16), z >> 46));
            vst1q_u8(p[i].q + 16*j, vsriq_n_u8(b, a, 4));
            p[i].scales[j] = (z >> 59) | 1;
        }
        p[i].d = w[i].d;
    }
}

static inline void qwen_pack_iq2_xs(int nb, int nr, void *packed, const void *src) {
    qwen_cached_iq2 *__restrict p = (qwen_cached_iq2 *)packed;
    const block_iq2_xs *__restrict w = (const block_iq2_xs *)src;
    for (int i = 0; i < nb*nr; ++i) {
        uint32_t ids[16];
        memcpy(ids, w[i].qs, sizeof ids);
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            const uint8x16_t a = vreinterpretq_u8_s8(qwen_iq2_xs_rows16(ids[2*j]));
            const uint8x16_t b = vreinterpretq_u8_s8(qwen_iq2_xs_rows16(ids[2*j + 1]));
            vst1q_u8(p[i].q + 16*j, vsriq_n_u8(b, a, 4));
        }
        vst1_u8(p[i].scales, vld1_u8(w[i].scales));
        p[i].d = w[i].d;
    }
}

#define QWEN_CIQ2_INLINE static inline __attribute__((always_inline))
QWEN_CIQ2_INLINE int32x4_t qwen_cached_iq2_partial(const qwen_cached_iq2 *w, const block_q8_K *v, int xs) {
    const int8x16_t table = {8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -43, -25, -8};
    int32x4_t dots[8];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        const uint8x16_t q = vld1q_u8(w->q + 16*j);
        const int8x16_t a = vqtbl1q_s8(table, vandq_u8(q, vdupq_n_u8(15)));
        const int8x16_t b = vqtbl1q_s8(table, vshrq_n_u8(q, 4));
        const int32x4_t u = vdotq_s32(vdupq_n_s32(0), a, vld1q_s8(v->qs + 32*j));
        const int32x4_t t = vdotq_s32(xs ? vdupq_n_s32(0) : u, b, vld1q_s8(v->qs + 32*j + 16));
        dots[j] = xs ? vpaddq_s32(u, t) : t;
    }
    const uint8x8_t sc = vld1_u8(w->scales);
    if (xs) {
        const uint8x8x2_t z = vzip_u8(vand_u8(sc, vdup_n_u8(15)), vshr_n_u8(sc, 4));
        const uint8x16_t s = vorrq_u8(vshlq_n_u8(vcombine_u8(z.val[0], z.val[1]), 1), vdupq_n_u8(1));
        const int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(s)));
        const int16x8_t hi = vreinterpretq_s16_u16(vmovl_high_u8(s));
        const int32x4_t a = vmulq_s32(vpaddq_s32(dots[0], dots[1]), vmovl_s16(vget_low_s16(lo)));
        const int32x4_t b = vmlaq_s32(a, vpaddq_s32(dots[2], dots[3]), vmovl_high_s16(lo));
        const int32x4_t c = vmulq_s32(vpaddq_s32(dots[4], dots[5]), vmovl_s16(vget_low_s16(hi)));
        return vaddq_s32(b, vmlaq_s32(c, vpaddq_s32(dots[6], dots[7]), vmovl_high_s16(hi)));
    }
    const int16x8_t s = vreinterpretq_s16_u16(vmovl_u8(sc));
    const int32x4_t a = vpaddq_s32(vpaddq_s32(dots[0], dots[1]), vpaddq_s32(dots[2], dots[3]));
    const int32x4_t b = vpaddq_s32(vpaddq_s32(dots[4], dots[5]), vpaddq_s32(dots[6], dots[7]));
    return vmlaq_s32(vmulq_s32(a, vmovl_s16(vget_low_s16(s))), b, vmovl_high_s16(s));
}

QWEN_CIQ2_INLINE void qwen_cached_iq2_run(int nb, int nr, int count, float *const dst[], const void *packed,
                                         const void *const vy[], int xs) {
    const qwen_cached_iq2 *__restrict w = (const qwen_cached_iq2 *)packed;
    const block_q8_K *v[4];
    for (int t = 0; t < count; ++t) v[t] = (const block_q8_K *)vy[t];
    // For XXS with one activation, pair adjacent output rows. With two
    // activations, both lanes instead share the decoded weight vector.
    if (count == 2 || (count == 1 && !xs && !(nr & 1))) {
        const int paired = count == 1;
        for (int r = 0; r < nr; r += paired ? 2 : 1) {
            float32x2_t sum = vdup_n_f32(0);
#pragma clang loop unroll(disable)
            for (int i = 0; i < nb; ++i) {
                const qwen_cached_iq2 *w0 = w + r*nb + i;
                const qwen_cached_iq2 *w1 = paired ? w0 + nb : w0;
                const block_q8_K *a = v[0] + i, *b = v[paired ? 0 : 1] + i;
                const int32x4_t p = vpaddq_s32(qwen_cached_iq2_partial(w0, a, xs),
                                                 qwen_cached_iq2_partial(w1, b, xs));
                const int32x2_t d = vpadd_s32(vget_low_s32(p), vget_high_s32(p));
                float16_t d0, d1;
                memcpy(&d0, &w0->d, sizeof d0);
                memcpy(&d1, &w1->d, sizeof d1);
                const float32x2_t sx = {(float)d0, (float)d1}, sy = {a->d, b->d};
                const float32x2_t dot = xs ? vcvt_f32_s32(d) : vcvt_n_f32_s32(d, 1);
                sum = vfma_f32(sum, vmul_f32(sx, sy), dot);
            }
            sum = vmul_n_f32(sum, xs ? 0.125f : 0.25f);
            if (paired) {
                vst1_f32(dst[0] + r, sum);
            } else {
                dst[0][r] = vget_lane_f32(sum, 0);
                dst[1][r] = vget_lane_f32(sum, 1);
            }
        }
        return;
    }
    for (int r = 0; r < nr; ++r) {
        float sum[4] = {0};
#pragma clang loop unroll(disable)
        for (int i = 0; i < nb; ++i, ++w) {
            float16_t scale;
            memcpy(&scale, &w->d, sizeof scale);
#pragma clang loop unroll(full)
            for (int t = 0; t < count; ++t) {
                const int32_t dot = vaddvq_s32(qwen_cached_iq2_partial(w, v[t]+i, xs));
                const float factor = (float)scale * v[t][i].d;
                sum[t] = __builtin_fmaf(factor, (float)dot * (xs ? 1.f : 0.5f), sum[t]);
            }
        }
        for (int t = 0; t < count; ++t) dst[t][r] = sum[t] * (xs ? 0.125f : 0.25f);
    }
}

#define QWEN_CIQ2_RUN(kind, xs) \
static inline void qwen_run_iq2_##kind(int nb, int nr, int count, float *const dst[], const void *packed, \
                                       const void *const vy[]) { \
    switch (count) { \
        case 1: qwen_cached_iq2_run(nb, nr, 1, dst, packed, vy, xs); break; \
        case 2: qwen_cached_iq2_run(nb, nr, 2, dst, packed, vy, xs); break; \
        case 3: qwen_cached_iq2_run(nb, nr, 3, dst, packed, vy, xs); break; \
        case 4: qwen_cached_iq2_run(nb, nr, 4, dst, packed, vy, xs); break; \
    } \
}
QWEN_CIQ2_RUN(xxs, 0)
QWEN_CIQ2_RUN(xs, 1)
#undef QWEN_CIQ2_RUN
#undef QWEN_CIQ2_INLINE
