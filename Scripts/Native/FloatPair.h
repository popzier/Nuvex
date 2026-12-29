#pragma once
#include <arm_neon.h>

// Qwen4 F32 MoE router. The original NEON dot keeps four FMA streams
// and combines (0 + 2) + (1 + 3) before horizontally reducing.
static inline void qwen_router_two(const float *w, const float *a, float *z, int stride) {
    float32x4_t sum[2][2][4] = {0};
    for (int i = 0; i < 2048; i += 16) {
        for (int j = 0; j < 4; ++j) {
            const int k = i + 4*j;
            const float32x4_t x = vld1q_f32(a+k), y = vld1q_f32(a+k+2048);
            for (int r = 0; r < 2; ++r) {
                const float32x4_t b = vld1q_f32(w+k+2048*r);
                sum[r][0][j] = vfmaq_f32(sum[r][0][j], b, x);
                sum[r][1][j] = vfmaq_f32(sum[r][1][j], b, y);
            }
        }
    }
    for (int r = 0; r < 2; ++r)
        for (int t = 0; t < 2; ++t) {
            const float32x4_t *v = sum[r][t];
            z[t*stride+r] = vaddvq_f32(vaddq_f32(vaddq_f32(v[0],v[2]), vaddq_f32(v[1],v[3])));
        }
}

// Preserve BF16Dot.h's widening, FP32 product and four FP64 accumulators.
static inline float32x4_t qwen_bf_load(const ggml_bf16_t *p) {
    uint16x4_t x;
    memcpy(&x, p, sizeof(x));
    return vreinterpretq_f32_u32(vshll_n_u16(x, 16));
}

static inline void qwen_bf_two(const ggml_bf16_t *w, const ggml_bf16_t *a, float *z, int stride) {
    float64x2_t sum[2][2][4] = {0};
    for (int i = 0; i < 2048; i += 8) {
        for (int j = 0; j < 2; ++j) {
            const int k = i + 4*j;
            const float32x4_t x[2] = { qwen_bf_load(a+k), qwen_bf_load(a+k+2048) };
            for (int r = 0; r < 2; ++r) {
                const float32x4_t b = qwen_bf_load(w+k+2048*r);
                for (int t = 0; t < 2; ++t) {
                    const float32x4_t p = vmulq_f32(b, x[t]);
                    sum[r][t][2*j] = vaddq_f64(sum[r][t][2*j], vcvt_f64_f32(vget_low_f32(p)));
                    sum[r][t][2*j+1] = vaddq_f64(sum[r][t][2*j+1], vcvt_high_f64_f32(p));
                }
            }
        }
    }
    for (int r = 0; r < 2; ++r)
        for (int t = 0; t < 2; ++t) {
            const float64x2_t *v = sum[r][t];
            z[t*stride+r] = (float)vaddvq_f64(vaddq_f64(vaddq_f64(v[0],v[1]), vaddq_f64(v[2],v[3])));
        }
}

static bool qwen_pair_float(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    const struct ggml_tensor *w = z->src[0], *x = z->src[1];
    if (p->nth != 8 || z->ne[1] != 2 || !w || !x || z->src[2] ||
        (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16) ||
        ggml_get_op_params_i32(z, 1) != 0) return false;
    const bool bf = w->type == GGML_TYPE_BF16;
    const int64_t m = z->ne[0];
    if ((bf ? (m != 128 && m != 512 && m != 2048 && m != 8192) : m != 256) ||
        w->ne[0] != 2048 || w->ne[1] != m || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous(w) || !qwen_compact(x, 2048, 2, 1) || !qwen_compact(z, (int)m, 2, 1) ||
        (w->buffer && !ggml_backend_buffer_is_host(w->buffer)) ||
        (x->buffer && !ggml_backend_buffer_is_host(x->buffer)) ||
        (z->buffer && !ggml_backend_buffer_is_host(z->buffer)) ||
        qwen_ranges_overlap(w->data, ggml_nbytes(w), z->data, ggml_nbytes(z)) ||
        qwen_ranges_overlap(x->data, ggml_nbytes(x), z->data, ggml_nbytes(z))) return false;

    float *out = z->data;
    if (!bf) {
        for (int r = p->ith*32; r < (p->ith+1)*32; r += 2)
            qwen_router_two((const float *)w->data + r*2048, x->data, out+r, (int)m);
    } else {
        if (!p->wdata || p->wsize < 4096*sizeof(ggml_bf16_t)) return false;
        ggml_bf16_t *in = p->wdata;
        const int start = 512*p->ith;
        ggml_fp32_to_bf16_row((const float *)x->data+start, in+start, 512);
        if (p->ith == 0) ggml_threadpool_chunk_set(p->threadpool, 8);
        ggml_barrier(p->threadpool);
        const int tile = m < 512 ? 16 : 32;
        for (int i = p->ith; i < m/tile; i = ggml_threadpool_chunk_add(p->threadpool, 1)) {
            for (int r = tile*i; r < tile*(i+1); r += 2)
                qwen_bf_two((const ggml_bf16_t *)w->data + r*2048, in, out+r, (int)m);
        }
    }
    return true;
}
