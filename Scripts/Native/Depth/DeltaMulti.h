#pragma once
// Two independent rows of one 128x128 Qwen4 state share K and Q. Each step
// retains the same four FP32 accumulators and reduction as qwen_delta_step.
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>

typedef struct {
    const float *k, *v, *q;
    float decay, beta;
} qwen_delta_token;

#define QWEN_GDN_INLINE static inline __attribute__((always_inline))

QWEN_GDN_INLINE float32x2_t qwen_gdn_sum(float32x4_t lanes[2][4]) {
    const float32x4_t a = vaddq_f32(vaddq_f32(lanes[0][0], lanes[0][2]), vaddq_f32(lanes[0][1], lanes[0][3]));
    const float32x4_t b = vaddq_f32(vaddq_f32(lanes[1][0], lanes[1][2]), vaddq_f32(lanes[1][1], lanes[1][3]));
    const float32x4_t p = vpaddq_f32(a, b);
    return vpadd_f32(vget_low_f32(p), vget_high_f32(p));
}

QWEN_GDN_INLINE float32x2_t qwen_gdn_start(float32x4_t *row, const float *src, const qwen_delta_token *step,
                                           int j) {
    float32x4_t dot[2][4] = {0};
#pragma clang loop unroll(disable)
    for (int r = 0; r < 32; r += 4) {
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) {
            const int i = r + c;
            const float32x4_t k = vld1q_f32(step->k + 4 * i);
            for (int l = 0; l < 2; l++) {
                const float32x4_t a = vmulq_n_f32(vld1q_f32(src + 128 * l + 4 * i), step->decay);
                row[2 * i + l] = a;
                dot[l][c] = vfmaq_f32(dot[l][c], a, k);
            }
        }
    }
    return vmul_n_f32(vsub_f32(vld1_f32(step->v + j), qwen_gdn_sum(dot)), step->beta);
}

// Update the current rows while forming the next step's decayed K dot.
// Only the replay boundary commits to the persistent state. Replay tokens
// have no query and produce no visible scores.
QWEN_GDN_INLINE float32x2_t qwen_gdn_advance(float32x4_t *row, float32x2_t delta, const qwen_delta_token *step,
                                             int j, float *output, float *commit, int final) {
    float32x4_t dot[2][4] = {0}, sum[2][4] = {0};
    const qwen_delta_token *next = step + 1;
#pragma clang loop unroll(disable)
    for (int r = 0; r < 32; r += 4) {
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) {
            const int i = r + c;
            const float32x4_t k = vld1q_f32(step->k + 4 * i);
            const float32x4_t a = vfmaq_lane_f32(row[2 * i], k, delta, 0);
            const float32x4_t b = vfmaq_lane_f32(row[2 * i + 1], k, delta, 1);
            if (commit) {
                vst1q_f32(commit + 4 * i, a);
                vst1q_f32(commit + 128 + 4 * i, b);
            }
            if (output) {
                const float32x4_t q = vld1q_f32(step->q + 4 * i);
                sum[0][c] = vfmaq_f32(sum[0][c], a, q);
                sum[1][c] = vfmaq_f32(sum[1][c], b, q);
            }
            if (!final) {
                const float32x4_t nk = vld1q_f32(next->k + 4 * i);
                const float32x4_t x = vmulq_n_f32(a, next->decay);
                const float32x4_t y = vmulq_n_f32(b, next->decay);
                row[2 * i] = x;
                row[2 * i + 1] = y;
                dot[0][c] = vfmaq_f32(dot[0][c], x, nk);
                dot[1][c] = vfmaq_f32(dot[1][c], y, nk);
            }
        }
    }
    if (output)
        vst1_f32(output + j, vmul_n_f32(qwen_gdn_sum(sum), 1.f / sqrtf(128.f)));
    if (final)
        return vdup_n_f32(0);
    return vmul_n_f32(vsub_f32(vld1_f32(next->v + j), qwen_gdn_sum(dot)), next->beta);
}

// steps points to the caller's private stack array, disjoint from all data buffers.
// Entries are the accepted prefix followed by new tokens. One KiB of row scratch.
// The caller must prove the speculative state is private before discarding it.
static __attribute__((noinline)) void qwen_delta_multi(float *state, float *evolved, float *out,
#if defined(QWEN_DELTA_NO_SCRATCH) && QWEN_DELTA_NO_SCRATCH
                                                       const qwen_delta_token *__restrict steps, int replay, int n) {
#else
                                                       const qwen_delta_token *steps, int replay, int n) {
#endif
    for (int j = 0; j < 128; j += 2) {
        float32x4_t row[64];
        float *s = state + 128 * j;
        float32x2_t delta = qwen_gdn_start(row, s, steps, j);
        for (int i = 0; i + 1 < replay; i++) delta = qwen_gdn_advance(row, delta, steps + i, j, NULL, NULL, 0);
        if (replay)
            delta = qwen_gdn_advance(row, delta, steps + replay - 1, j, NULL, s, 0);
        for (int i = 0; i + 1 < n; i++)
            delta = qwen_gdn_advance(row, delta, steps + replay + i, j, out + 4096 * i, NULL, 0);
        qwen_gdn_advance(row, delta, steps + replay + n - 1, j, out + 4096 * (n - 1),
                         evolved ? evolved + 128 * j : NULL, 1);
    }
}
#undef QWEN_GDN_INLINE
