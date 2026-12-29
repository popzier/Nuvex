#pragma once

#include <arm_neon.h>
#include <string.h>

// Widen the raw BF16 bit patterns exactly. Every product is computed at
// FP32 precision, as in the scalar ggml path. FP64 lanes limit the effect
// of changing summation order. There is no FP16 rounding or saturation.
static inline double qwen_bf16_dot(int n, const ggml_bf16_t *x, const ggml_bf16_t *y) {
    static_assert(sizeof(ggml_bf16_t) == 2, "Unexpected BF16 layout");
    float64x2_t a = vdupq_n_f64(0), b = a, c = a, d = a;
    int i = 0;
    for (; i <= n - 8; i += 8) {
        uint16x8_t vx, vy;
        memcpy(&vx, x + i, sizeof vx);
        memcpy(&vy, y + i, sizeof vy);
        const float32x4_t p = vmulq_f32(
            vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx), 16)),
            vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy), 16)));
        const float32x4_t q = vmulq_f32(
            vreinterpretq_f32_u32(vshll_high_n_u16(vx, 16)),
            vreinterpretq_f32_u32(vshll_high_n_u16(vy, 16)));
        a = vaddq_f64(a, vcvt_f64_f32(vget_low_f32(p)));
        b = vaddq_f64(b, vcvt_high_f64_f32(p));
        c = vaddq_f64(c, vcvt_f64_f32(vget_low_f32(q)));
        d = vaddq_f64(d, vcvt_high_f64_f32(q));
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(a, b), vaddq_f64(c, d)));
    for (; i < n; ++i) {
        const uint32_t xi = (uint32_t) x[i].bits << 16;
        const uint32_t yi = (uint32_t) y[i].bits << 16;
        float xf, yf;
        memcpy(&xf, &xi, sizeof xf);
        memcpy(&yf, &yi, sizeof yf);
        sum += (double)(xf * yf);
    }
    return sum;
}
