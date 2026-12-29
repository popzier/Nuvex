#pragma once
// Include after IQ1Multi.h on little-endian AArch64 with DOTPROD.
// Packed data is immutable. A pack of nr rows uses nr * 8 * 144 bytes.
// For a full expert, slice only on groups of four rows. For example,
// run 64 rows at packed + first * 1152 bytes for first = 0,64,...,448.
// A final partial group must be consumed in full. The source is the
// original contiguous IQ1_S or IQ1_M tensor, with 2048 inputs per row.
// Each signed grid value {-9,-7,-1,1,7,9} is encoded as the
// low four bits of floor(value / 2). The six codes are distinct.
#include "IQ1Multi.h"

typedef struct {
    float d;
    uint32_t pad;
    uint8_t scales[8];
    uint8_t q[128];
} qwen_iq1_cached;
typedef char qwen_iq1_size_check[sizeof(qwen_iq1_cached) == 144 ? 1 : -1];

static inline uint8x16_t qwen_iq1_codes(uint64_t i) {
    const int8x16_t a = vcombine_s8(qwen_iq1m_grid[(uint16_t)i], qwen_iq1m_grid[(uint16_t)(i >> 16)]);
    const int8x16_t b = vcombine_s8(qwen_iq1m_grid[(uint16_t)(i >> 32)], qwen_iq1m_grid[(uint16_t)(i >> 48)]);
    return vsliq_n_u8(vshrq_n_u8(vreinterpretq_u8_s8(a), 1), vshrq_n_u8(vreinterpretq_u8_s8(b), 1), 4);
}

typedef struct {
    uint8x16_t ids[4];
    uint8x8_t scales;
    float d;
} qwen_iq1_meta;

static inline void qwen_iq1_pack_block(qwen_iq1_meta *w, const uint8_t *q, uint8x16x2_t h, uint16_t d) {
    const uint8x16x2_t a = vzipq_u8(vld1q_u8(q), h.val[0]);
    const uint8x16x2_t b = vzipq_u8(vld1q_u8(q + 16), h.val[1]);
    w->ids[0] = a.val[0];
    w->ids[1] = a.val[1];
    w->ids[2] = b.val[0];
    w->ids[3] = b.val[1];
    float16_t scale;
    memcpy(&scale, &d, sizeof(d));
    w->d = (float)scale;
}

static inline void qwen_prepare_iq1_s(qwen_iq1_meta *w, const void *src, int k) {
    const block_iq1_s *x = (const block_iq1_s *)src;
    const uint16x8_t h = vld1q_u16(x[k].qh);
    const uint16x8_t sign =
        vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(h), 15)), vdupq_n_u16(0x0808));
    const uint16x8_t h2 = vshrq_n_u16(h, 6);
    const uint16x8_t f = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h, h, 5), sign);
    const uint16x8_t s = vbslq_u16(vdupq_n_u16(0x0707), vsliq_n_u16(h2, h2, 5), sign);
    const uint16x8x2_t high = vzipq_u16(f, s);
    const uint8x16x2_t hi = {{vreinterpretq_u8_u16(high.val[0]), vreinterpretq_u8_u16(high.val[1])}};
    qwen_iq1_pack_block(w, x[k].qs, hi, x[k].d);
    w->scales = (vmovn_u16(vorrq_u16(vandq_u16(vshrq_n_u16(h, 11), vdupq_n_u16(14)), vdupq_n_u16(1))));
}

static inline void qwen_prepare_iq1_m(qwen_iq1_meta *w, const void *src, int k) {
    const block_iq1_m *x = (const block_iq1_m *)src;
    const uint8x16_t idx0 = {0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3};
    const uint8x16_t idx1 = {4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7};
    const uint8x16_t high = vld1q_u8(x[k].qh);
    const uint8x16x2_t hi = vzipq_u8(vandq_u8(high, vdupq_n_u8(15)), vshrq_n_u8(high, 4));
    uint64_t raw;
    memcpy(&raw, x[k].scales, 8);
    const uint16_t bits = (uint16_t)(((raw & 0xf000f000f000f000ULL) * 0x1001001001ULL) >> 48);
    qwen_iq1_pack_block(w, x[k].qs, hi, bits);
    const uint8x16_t sc = vreinterpretq_u8_u64(vdupq_n_u64(raw));
    const int8x8_t lo = vmovn_s16(qwen_iq1m_scales(sc, idx0));
    const int8x8_t up = vmovn_s16(qwen_iq1m_scales(sc, idx1));
    const int8x16_t v = vcombine_s8(lo, up);
    w->scales = (vreinterpret_u8_s8(vsli_n_s8(vget_low_s8(vuzp1q_s8(v, v)), vget_low_s8(vuzp2q_s8(v, v)), 4)));
}

// Eight of these blocks hold four output rows. Each group of 32 inputs
// uses one scale per row for IQ1_S, two nibble scales for IQ1_M. ST4
// interleaves rows by four-byte words, matching SDOT's output lanes.
typedef struct {
    float d[4];
    uint8_t scales[32];
    uint8_t pad[16];
    uint32_t words[128];
} qwen_iq1_tile;
typedef char qwen_iq1_tile_check[sizeof(qwen_iq1_tile) == 576 ? 1 : -1];

#define QWEN_IQ1_TILED static inline __attribute__((always_inline))

QWEN_IQ1_TILED void qwen_iq1_tile_pack(int nr, void *packed, const void *src, int is_m) {
    dispatch_once_f(&qwen_iq1m_once, NULL, qwen_iq1m_init);
    qwen_iq1_tile *out = (qwen_iq1_tile *)packed;
    int r = 0;
    for (; r + 4 <= nr; r += 4) {
        for (int b = 0; b < 8; ++b, ++out) {
            qwen_iq1_meta m[4];
            uint8x8x4_t scales;
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const int k = 8 * (r + j) + b;
                if (is_m)
                    qwen_prepare_iq1_m(m + j, src, k);
                else
                    qwen_prepare_iq1_s(m + j, src, k);
                out->d[j] = m[j].d;
                scales.val[j] = m[j].scales;
            }
            vst4_u8(out->scales, scales);
            vst1q_u8(out->pad, vdupq_n_u8(0));
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                uint32x4x4_t lo, hi;
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint64x2_t id = vreinterpretq_u64_u8(m[j].ids[g]);
                    uint64_t a = vgetq_lane_u64(id, 0), b1 = vgetq_lane_u64(id, 1);
                    __asm__("" : "+r"(a), "+r"(b1));
                    lo.val[j] = vreinterpretq_u32_u8(qwen_iq1_codes(a));
                    hi.val[j] = vreinterpretq_u32_u8(qwen_iq1_codes(b1));
                }
                vst4q_u32(out->words + 32 * g, lo);
                vst4q_u32(out->words + 32 * g + 16, hi);
            }
        }
    }
    qwen_iq1_cached *tail = (qwen_iq1_cached *)out;
    for (int k = r * 8; k < nr * 8; ++k, ++tail) {
        qwen_iq1_meta m;
        if (is_m)
            qwen_prepare_iq1_m(&m, src, k);
        else
            qwen_prepare_iq1_s(&m, src, k);
        tail->d = m.d;
        tail->pad = 0;
        vst1_u8(tail->scales, m.scales);
        for (int g = 0; g < 4; ++g) {
            const uint64x2_t id = vreinterpretq_u64_u8(m.ids[g]);
            vst1q_u8(tail->q + 32 * g, qwen_iq1_codes(vgetq_lane_u64(id, 0)));
            vst1q_u8(tail->q + 32 * g + 16, qwen_iq1_codes(vgetq_lane_u64(id, 1)));
        }
    }
}

QWEN_IQ1_TILED int32x4_t qwen_iq1_lane(int32x4_t acc, int8x16_t w, int8x16_t y, int j) {
    switch (j) {
        case 0:
            return vdotq_laneq_s32(acc, w, y, 0);
        case 1:
            return vdotq_laneq_s32(acc, w, y, 1);
        case 2:
            return vdotq_laneq_s32(acc, w, y, 2);
        default:
            return vdotq_laneq_s32(acc, w, y, 3);
    }
}

// 256 * 9 * 128 * 15 < 2^24, so integer reduction and conversion
// with three fractional bits are exact. Keep all eight FMAs in order.
QWEN_IQ1_TILED void qwen_iq1_tile_run(int nr, int count, int is_m, float *const dst[], const void *packed,
                                      const void *const vy[]) {
    const qwen_iq1_tile *w = (const qwen_iq1_tile *)packed;
    const int8x16_t lut = {1, 0, 0, 7, 9, 0, 0, 0, 0, 0, 0, -9, -7, 0, 0, -1};
    int r = 0;
    for (; r + 4 <= nr; r += 4) {
        float32x4_t acc[4] = {vdupq_n_f32(0)};
#pragma clang loop unroll(disable)
        for (int b = 0; b < 8; ++b, ++w) {
            int32x4_t sums[4] = {vdupq_n_s32(0)};
#pragma clang loop unroll_count(4)
            for (int g = 0; g < 8; ++g) {
                int32x4_t lo[4] = {vdupq_n_s32(0)}, hi[4] = {vdupq_n_s32(0)};
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint8x16_t q = vreinterpretq_u8_u32(vld1q_u32(w->words + 16 * g + 4 * j));
                    const int8x16_t a = vqtbl1q_s8(lut, vandq_u8(q, vdupq_n_u8(15)));
                    const int8x16_t d = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
#pragma clang loop unroll(full)
                    for (int t = 0; t < count; ++t) {
                        const int8_t *y = ((const block_q8_K *)vy[t])[b].qs + 32 * g;
                        lo[t] = qwen_iq1_lane(lo[t], a, vld1q_s8(y), j);
                        if (is_m)
                            hi[t] = qwen_iq1_lane(hi[t], d, vld1q_s8(y + 16), j);
                        else
                            lo[t] = qwen_iq1_lane(lo[t], d, vld1q_s8(y + 16), j);
                    }
                }
                const uint8x16_t idx = {0, 64, 64, 64, 1, 64, 64, 64, 2, 64, 64, 64, 3, 64, 64, 64};
                const uint8x16_t ix = vaddq_u8(idx, vdupq_n_u8((g % 4) * 4));
                const uint8x16_t raw = vld1q_u8(w->scales + 16 * (g / 4));
                const uint32x4_t sc = vreinterpretq_u32_u8(vqtbl1q_u8(raw, ix));
                const int32x4_t sl = vreinterpretq_s32_u32(is_m ? vandq_u32(sc, vdupq_n_u32(15)) : sc);
                const int32x4_t sh = vreinterpretq_s32_u32(vshrq_n_u32(sc, 4));
#pragma clang loop unroll(full)
                for (int t = 0; t < count; ++t) {
                    sums[t] = vmlaq_s32(sums[t], lo[t], sl);
                    if (is_m)
                        sums[t] = vmlaq_s32(sums[t], hi[t], sh);
                }
            }
            const float32x4_t weight = vld1q_f32(w->d);
#pragma clang loop unroll(full)
            for (int t = 0; t < count; ++t) {
                const float yd = ((const block_q8_K *)vy[t])[b].d;
                acc[t] = vfmaq_f32(acc[t], vmulq_n_f32(weight, yd), vcvtq_n_f32_s32(sums[t], 3));
            }
        }
        for (int t = 0; t < count; ++t)
            vst1q_f32(dst[t] + r, acc[t]);
    }
    // Partial groups use a dense row layout. The fast path requests
    // full 64-row tiles, so keep this cleanup path small.
    const qwen_iq1_cached *tail = (const qwen_iq1_cached *)w;
    for (; r < nr; ++r, tail += 8) {
        for (int t = 0; t < count; ++t) {
            const block_q8_K *y = (const block_q8_K *)vy[t];
            float sum = 0;
            for (int b = 0; b < 8; ++b) {
                int dot = 0;
                for (int g = 0; g < 8; ++g) {
                    const uint8x16_t q = vld1q_u8(tail[b].q + 16 * g);
                    const int8x16_t a = vqtbl1q_s8(lut, vandq_u8(q, vdupq_n_u8(15)));
                    const int8x16_t d = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                    const int8_t *src = y[b].qs + 32 * g;
                    const int32x4_t z = vdupq_n_s32(0);
                    int sc = tail[b].scales[g];
                    dot += vaddvq_s32(vdotq_s32(z, a, vld1q_s8(src))) * (sc & 15);
                    dot += vaddvq_s32(vdotq_s32(z, d, vld1q_s8(src + 16))) * (is_m ? sc >> 4 : sc);
                }
                sum = __builtin_fmaf(tail[b].d * y[b].d, (float)dot * 0.125f, sum);
            }
            dst[t][r] = sum;
        }
    }
}

static inline void qwen_pack_iq1_s(int nr, void *p, const void *s) { qwen_iq1_tile_pack(nr, p, s, 0); }
static inline void qwen_pack_iq1_m(int nr, void *p, const void *s) { qwen_iq1_tile_pack(nr, p, s, 1); }

#undef QWEN_IQ1_TILED
#define QWEN_IQ1_RUN(name, im)                                                                                    \
    static inline void name(int nr, int count, float *const dst[], const void *packed, const void *const vy[]) {  \
        switch (count) {                                                                                          \
            case 1:                                                                                               \
                qwen_iq1_tile_run(nr, 1, im, dst, packed, vy);                                                    \
                break;                                                                                            \
            case 2:                                                                                               \
                qwen_iq1_tile_run(nr, 2, im, dst, packed, vy);                                                    \
                break;                                                                                            \
            case 3:                                                                                               \
                qwen_iq1_tile_run(nr, 3, im, dst, packed, vy);                                                    \
                break;                                                                                            \
            case 4:                                                                                               \
                qwen_iq1_tile_run(nr, 4, im, dst, packed, vy);                                                    \
                break;                                                                                            \
        }                                                                                                         \
    }
QWEN_IQ1_RUN(qwen_run_iq1_s, 0)
QWEN_IQ1_RUN(qwen_run_iq1_m, 1)
#undef QWEN_IQ1_RUN
