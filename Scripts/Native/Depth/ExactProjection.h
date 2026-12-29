#pragma once
// BF16 and F32 projection helpers shared by the simulator and numerical checks.
#include "BF16Dot.h"

// b13721 reduces F32 router inputs through four independent FMA streams.
// Keep the same per-lane order for three tokens and two experts at once.
static inline void qwen_router_three(const float *w, const float *a, float *z, int stride) {
    float32x4_t sum[2][3][4] = {0};
    for (int i = 0; i < 2048; i += 16) {
        for (int j = 0; j < 4; ++j) {
            const int k = i + 4*j;
            const float32x4_t x[3] = {vld1q_f32(a+k), vld1q_f32(a+k+2048), vld1q_f32(a+k+4096)};
            for (int r = 0; r < 2; ++r) {
                const float32x4_t b = vld1q_f32(w+k+r*2048);
                for (int t = 0; t < 3; ++t) sum[r][t][j] = vfmaq_f32(sum[r][t][j], b, x[t]);
            }
        }
    }
    for (int r = 0; r < 2; ++r) {
        for (int t = 0; t < 3; ++t) {
            const float32x4_t *v = sum[r][t];
            z[t*stride+r] = vaddvq_f32(vaddq_f32(vaddq_f32(v[0],v[2]), vaddq_f32(v[1],v[3])));
        }
    }
}

// The rounded BF16 activations are reused by every output row. Nonzero
// magnitudes must be in [2^-63, 2^62). Test raw bits to include both zeros
// and to exclude infinities, subnormals and NaNs, independent of FPCR.
static inline bool qwen_bf_expand(const ggml_bf16_t *a, double *out, int count) {
    uint16x8_t bad = vdupq_n_u16(0);
    for (int i = 0; i < count; i += 8) {
        uint16x8_t x;
        memcpy(&x, a+i, sizeof x);
        const uint16x8_t mag = vandq_u16(x, vdupq_n_u16(0x7fff));
        const uint16x8_t off = vsubq_u16(mag, vdupq_n_u16(0x2000));
        bad = vorrq_u16(bad, vbicq_u16(vcgeq_u16(off, vdupq_n_u16(0x3e80)), vceqzq_u16(mag)));
        const float32x4_t l = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(x), 16));
        const float32x4_t h = vreinterpretq_f32_u32(vshll_high_n_u16(x, 16));
        vst1q_f64(out+i+0, vcvt_f64_f32(vget_low_f32(l)));
        vst1q_f64(out+i+2, vcvt_high_f64_f32(l));
        vst1q_f64(out+i+4, vcvt_f64_f32(vget_low_f32(h)));
        vst1q_f64(out+i+6, vcvt_high_f64_f32(h));
    }
    return vmaxvq_u16(bad) == 0;
}

// Nonzero weights in [2^-63, 2^65) give products in [2^-126, 2^127).
// Two BF16 significands have at most 16 product bits. Thus no FP32 product
// rounding is possible here. FP64 FMA gives the identical ordered double
// sum. Discard the row and recompute it normally if any weight fails.
static inline __attribute__((always_inline)) bool qwen_bf_exact(
        const ggml_bf16_t *w, const double *a, float *z, int stride, int rows) {
    float64x2_t sum[4][4] = {0};
    uint16x8_t bad = vdupq_n_u16(0);
    for (int i = 0; i < 2048; i += 8) {
        uint16x8_t bits;
        memcpy(&bits, w+i, sizeof bits);
        // After subtracting 0x2000, bit 14 selects out-of-range exponents
        // for either sign. Ignore both signed zeros.
        const uint16x8_t off = vsubq_u16(bits, vdupq_n_u16(0x2000));
        bad = vorrq_u16(bad, vbicq_u16(off, vceqzq_u16(vshlq_n_u16(bits, 1))));
        for (int j = 0; j < 2; ++j) {
            const float32x4_t b = vreinterpretq_f32_u32(j == 0 ?
                vshll_n_u16(vget_low_u16(bits), 16) : vshll_high_n_u16(bits, 16));
            const float64x2_t lo = vcvt_f64_f32(vget_low_f32(b));
            const float64x2_t hi = vcvt_high_f64_f32(b);
            for (int t = 0; t < rows; ++t) {
                const double *x = a+t*2048+i+4*j;
                sum[t][2*j]   = vfmaq_f64(sum[t][2*j], lo, vld1q_f64(x));
                sum[t][2*j+1] = vfmaq_f64(sum[t][2*j+1], hi, vld1q_f64(x+2));
            }
        }
    }
    if (vmaxvq_u16(vandq_u16(bad, vdupq_n_u16(0x4000)))) return false;
    for (int t = 0; t < rows; ++t) {
        const float64x2_t *v = sum[t];
        z[t*stride] = (float)vaddvq_f64(vaddq_f64(vaddq_f64(v[0],v[1]), vaddq_f64(v[2],v[3])));
    }
    return true;
}

static inline void qwen_bf_tile(const ggml_bf16_t *w, const ggml_bf16_t *in, const double *a,
                                float *z, int stride, int rows, int cols) {
    for (int r = 0; r < cols; ++r) {
        const ggml_bf16_t *b = w+r*2048;
        bool ok;
        if (rows == 2) ok = qwen_bf_exact(b, a, z+r, stride, 2);
        else if (rows == 3) ok = qwen_bf_exact(b, a, z+r, stride, 3);
        else ok = qwen_bf_exact(b, a, z+r, stride, 4);
        if (!ok) {
            for (int t = 0; t < rows; ++t)
                z[t*stride+r] = (float)qwen_bf16_dot(2048, b, in+t*2048);
        }
    }
}
