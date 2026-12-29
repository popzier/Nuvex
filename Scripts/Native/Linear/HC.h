#pragma once
#include "repack.h"
#include "PackedQ8.h"
#include <memory>
#include <new>

// Q8_0x4 x [8192,R]. Each of eight workers quantizes 32 K blocks
// straight into the shared I8MM layout. No raw Q8_0 scratch or repack.
namespace qwen_hc {
using qwen_packed8::Input;

static inline float quantize(const float *x, int8x8_t (&q)[4]) {
    float32x4_t v[8], m[4];
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i)
        v[i] = vld1q_f32(x + i * 4);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        m[i] = vmaxq_f32(vabsq_f32(v[2 * i]), vabsq_f32(v[2 * i + 1]));
    const float d = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3]))) / 127.f;
    const float inv = d ? 1.f / d : 0.f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const auto a = vcvtnq_s32_f32(vmulq_n_f32(v[2 * i], inv));
        const auto b = vcvtnq_s32_f32(vmulq_n_f32(v[2 * i + 1], inv));
        q[i] = vmovn_s16(vmovn_high_s32(vmovn_s32(a), b));
    }
    return d;
}

template <int R> static inline void prepare(Input<R> *__restrict p, const float *__restrict x, int id) {
    for (int i = id * 32; i < id * 32 + 32; ++i) {
        ::new (p + i) Input<R>;
        float32x4_t d = {};
#pragma clang loop unroll(full)
        for (int r = 0; r < R; r += 2) {
            int8x8_t a[4], b[4];
            d[r] = quantize(x + r * 8192 + i * 32, a);
            if (r + 1 < R)
                d[r + 1] = quantize(x + (r + 1) * 8192 + i * 32, b);
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j)
                p[i].q[j][r / 2] = vcombine_s8(a[j], r + 1 < R ? b[j] : a[j]);
        }
        p[i].d = vcvt_f32_f16(vcvt_f16_f32(d));
    }
}

// Keep each I8MM result in its original [w0*x0,w0*x1,w1*x0,w1*x1]
// lane order. For four rows we can reuse both duplicated weight scales.
// Unzip once after 256 FMAs, without regrouping floating-point sums.
static inline void four(float *out, const block_q8_0x4 *w, const Input<4> *p) {
    float32x4_t sum[2][4] = {};
    for (int i = 0; i < 256; ++i) {
        int32x4_t q[2][4] = {};
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
#pragma clang loop unroll(full)
            for (int g = 0; g < 2; ++g) {
                const auto &b = w[256 * g + i];
                const auto l = vld1q_s8(b.qs + 32 * j), h = vld1q_s8(b.qs + 32 * j + 16);
                q[g][0] = vmmlaq_s32(q[g][0], l, p[i].q[j][0]);
                q[g][1] = vmmlaq_s32(q[g][1], h, p[i].q[j][0]);
                q[g][2] = vmmlaq_s32(q[g][2], l, p[i].q[j][1]);
                q[g][3] = vmmlaq_s32(q[g][3], h, p[i].q[j][1]);
            }
        }
#pragma clang loop unroll(full)
        for (int g = 0; g < 2; ++g) {
            const auto d = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w[256 * g + i].d)));
#pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const auto act = vreinterpretq_f32_u64(vdupq_n_u64(vreinterpretq_u64_f32(p[i].d)[j]));
                sum[g][j * 2] =
                    vfmaq_f32(sum[g][j * 2], vcvtq_f32_s32(q[g][2 * j]), vmulq_f32(vzip1q_f32(d, d), act));
                sum[g][j * 2 + 1] = vfmaq_f32(sum[g][j * 2 + 1], vcvtq_f32_s32(q[g][2 * j + 1]),
                                              vmulq_f32(vzip2q_f32(d, d), act));
            }
        }
    }
    for (int g = 0; g < 2; ++g)
        for (int j = 0; j < 2; ++j) {
            vst1q_f32(out + 520 * j + 4 * g, vuzp1q_f32(sum[g][j * 2], sum[g][j * 2 + 1]));
            vst1q_f32(out + 520 * j + 260 + 4 * g, vuzp2q_f32(sum[g][j * 2], sum[g][j * 2 + 1]));
        }
}

template <int R> static inline void execute(const Input<R> *p, const block_q8_0x4 *w, float *out, int id) {
    constexpr int G = R == 3 ? 4 : 2;
    for (int g = id * 8; g < id * 8 + 8; g += G) {
        if constexpr (R == 4)
            four(out + 4 * g, w + g * 256, p);
        else
            qwen_packed8::tile<R, G>(256, out + 4 * g, 260, w + g * 256, p);
    }
    if (id == 7)
        qwen_packed8::tile<R, 1>(256, out + 256, 260, w + 64 * 256, p);
}

static inline size_t scratch(int rows) {
    return 256 * (rows == 2 ? sizeof(Input<2>) : sizeof(Input<4>)) + 15;
}

template <int R, class Params>
static inline bool run(const Params *params, const void *x, const void *w, void *out) {
    void *ptr = params->wdata;
    size_t size = params->wsize;
    auto *p = static_cast<Input<R> *>(std::align(alignof(Input<R>), 256 * sizeof(Input<R>), ptr, size));
    if (!p)
        return false;
#ifdef QWEN_LINEAR_TRIAL
    if (!params->ith) ++qwen_linear::used;
#endif
    prepare<R>(p, static_cast<const float *>(x), params->ith);
    qwen_team_sync(params);
    execute<R>(p, static_cast<const block_q8_0x4 *>(w), static_cast<float *>(out), params->ith);
    return true;
}
} // namespace qwen_hc
