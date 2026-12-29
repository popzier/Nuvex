#pragma once
// Simulator experiment. Before enabling on a particular runtime, compare
// every FP32 bit pattern in (-32,32) to that runtime's expf (GateExp.c).
// The replacement computes exp(-x), not the final sigmoid.
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>

static inline float64x2_t qg_exp64(float64x2_t x) {
    // x = n*log(2)+a. The ninth-order polynomial is evaluated in double.
    // |a| <= log(2)/2. Shift the normal result's exponent exactly.
    const float64x2_t n = vrndnq_f64(vmulq_n_f64(x, 1.4426950408889634));
    const float64x2_t a = vfmsq_n_f64(x, n, 0.6931471805599453);
    const float64x2_t b = vmulq_f64(a, a), c = vmulq_f64(b, b);
    const float64x2_t p1 = vfmaq_n_f64(vdupq_n_f64(0.5), a, 1./6.);
    const float64x2_t p2 = vfmaq_n_f64(vdupq_n_f64(1./24.), a, 1./120.);
    const float64x2_t p3 = vfmaq_n_f64(vdupq_n_f64(1./720.), a, 1./5040.);
    const float64x2_t p4 = vfmaq_n_f64(vdupq_n_f64(1./40320.), a, 1./362880.);
    const float64x2_t p = vfmaq_f64(vfmaq_f64(p1, p2, b), c, vfmaq_f64(p3, p4, b));
    const float64x2_t y = vfmaq_f64(vaddq_f64(vdupq_n_f64(1.), a), b, p);
    return vreinterpretq_f64_s64(vaddq_s64(vreinterpretq_s64_f64(y), vshlq_n_s64(vcvtq_s64_f64(n), 52)));
}

static inline uint32x4_t qg_lane(const float *src, float *out, uint32x4_t bits) {
    const float32x4_t x = vnegq_f32(vld1q_f32(src));
    const uint32x4_t ok = vcltq_f32(vabsq_f32(x), vdupq_n_f32(32.f));
    const float32x4_t safe = vbslq_f32(ok, x, vdupq_n_f32(0.f));
    const float64x2_t a = qg_exp64(vcvt_f64_f32(vget_low_f32(safe)));
    const float64x2_t b = qg_exp64(vcvt_high_f64_f32(safe));
    // The low 29 bits locate the value within a single FP32 spacing.
    // Send the band around the rounding midpoint (13/32,19/32) and
    // everything outside the tested domain to the system routine.
    const uint32x4_t m = vcombine_u32(vmovn_u64(vreinterpretq_u64_f64(a)), vmovn_u64(vreinterpretq_u64_f64(b)));
    const uint32x4_t offset = vandq_u32(vaddq_u32(m, vdupq_n_u32(0x0d000000)), vdupq_n_u32(0x1fffffff));
    const uint32x4_t uncertain = vcgtq_u32(offset, vdupq_n_u32(0x1a000000));
    vst1q_f32(out, vcvt_high_f32_f64(vcvt_f32_f64(a), b));
    return vandq_u32(vorrq_u32(uncertain, vmvnq_u32(ok)), bits);
}

static inline void qg_exp16(const float *src, float *out) {
    // Always use disjoint buffers. Only lanes marked below reread src.
    const uint32x4_t bits = { 1, 2, 4, 8 };
    const uint32x4_t a = qg_lane(src, out, bits);
    const uint32x4_t b = qg_lane(src+4, out+4, vshlq_n_u32(bits, 4));
    const uint32x4_t c = qg_lane(src+8, out+8, vshlq_n_u32(bits, 8));
    const uint32x4_t d = qg_lane(src+12, out+12, vshlq_n_u32(bits, 12));
    unsigned mask = vaddvq_u32(vorrq_u32(vorrq_u32(a, b), vorrq_u32(c, d)));
    while (mask) {
        const unsigned i = __builtin_ctz(mask);
        out[i] = expf(-src[i]);
        mask &= mask-1;
    }
}
