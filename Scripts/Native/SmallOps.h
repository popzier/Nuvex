#pragma once
// arm64 simulator only. All helpers here use compact F32 rows.
#include <arm_neon.h>
#include <math.h>

static bool qwen_compact(const struct ggml_tensor *t, int width, int rows, int tokens) {
    return t && t->type == GGML_TYPE_F32 && t->ne[0] == width && t->ne[1] == rows && t->ne[2] == tokens &&
           t->ne[3] == 1 && ggml_is_contiguous(t);
}

// The 9th value detects ties crossing the cut. For any tie in the
// selected prefix use the original libc++ sort and its exact tie order.
static bool qwen_top8(const float *src, int32_t *dst) {
    float best[9];
    int32_t ids[9] = {0};
    for (int i = 0; i < 9; ++i) best[i] = -INFINITY;
    for (int i = 0; i < 256; ++i) {
        const float x = src[i];
        if (!isfinite(x)) return false;
        if (x <= best[8]) continue;
        int j = 8;
        while (j > 0 && x > best[j - 1]) {
            best[j] = best[j - 1];
            ids[j] = ids[j - 1];
            --j;
        }
        best[j] = x;
        ids[j] = i;
    }
    for (int j = 0; j < 8; ++j)
        if (best[j] == best[j + 1]) return false;
    memcpy(dst, ids, 8 * sizeof(*ids));
    return true;
}

static bool qwen_router_top8(const struct ggml_cgraph *g, int i, const struct ggml_compute_params *p) {
    if (i + 1 >= g->n_nodes) return false;
    struct ggml_tensor *z = g->nodes[i];
    const struct ggml_tensor *v = g->nodes[i + 1], *x = z->src[0];
    if (z->type != GGML_TYPE_I32 || z->op_params[0] != GGML_SORT_ORDER_DESC || z->ne[1] < 1 || z->ne[1] > 8 ||
        !qwen_compact(x, 256, (int)z->ne[1], 1) || !ggml_are_same_shape(z, x) || !ggml_is_contiguous(z) ||
        v->op != GGML_OP_VIEW || v->src[0] != z || v->view_src != z || v->view_offs != 0 || v->type != GGML_TYPE_I32 ||
        v->ne[0] != 8 || v->ne[1] != z->ne[1] || v->ne[2] != 1 || v->ne[3] != 1 || v->nb[0] != sizeof(int32_t) ||
        v->nb[1] != z->nb[1] || !ggml_node_has_n_uses(g, i, 1))
        return false;
    // Same row ownership as ggml_compute_forward_argsort_f32. Fallback
    // recomputes this worker's rows only, even for mixed tied/untied input.
    for (int r = p->ith; r < z->ne[1]; r += p->nth) {
        if (!qwen_top8((const float *)x->data + 256 * r, (int32_t *)z->data + 256 * r)) {
            ggml_compute_forward_argsort(p, z);
            break;
        }
    }
    return true;
}

static bool qwen_ranges_overlap(const void *a, size_t na, const void *b, size_t nb) {
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x <= y ? y - x < na : x - y < nb;
}

static bool qwen_scale_rows(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    const struct ggml_tensor *x = z->src[0], *y = z->src[1];
    if (z->ne[2] < 1 || z->ne[2] > 8 || (z->ne[1] != 1 && z->ne[1] != 8)) return false;
    const int h = (int)z->ne[1], t = (int)z->ne[2];
    if (!qwen_compact(x, 2048, h, t) || !qwen_compact(y, 1, h, t) || !qwen_compact(z, 2048, h, t)) return false;
    const float *a = x->data, *b = y->data;
    float *out = z->data;
    // An in-place MUL can take its scale from a view into the same
    // row. In that case only the original whole-row worker may read it.
    const size_t bytes = 2048 * h * t * sizeof(float);
    if (qwen_ranges_overlap(out, bytes, b, h * t * sizeof(float)) ||
        (out != a && qwen_ranges_overlap(out, bytes, a, bytes)))
        return false;
    const int last = 64 * h * t * (p->ith + 1) / p->nth;
    for (int tile = 64 * h * t * p->ith / p->nth; tile < last; ++tile) {
        const int k = tile * 32;
        const float scale = b[tile / 64];
        for (int j = 0; j < 32; j += 4) vst1q_f32(out + k + j, vmulq_n_f32(vld1q_f32(a + k + j), scale));
    }
    return true;
}

static bool qwen_hc_post(struct ggml_tensor *z, const struct ggml_compute_params *p) {
#pragma clang fp contract(off)
    if (z->src[3] || z->ne[2] < 1 || z->ne[2] > 8) return false;
    const int t = (int)z->ne[2];
    if (!qwen_compact(z, 2048, 4, t) || !qwen_compact(z->src[0], 2048, t, 1) || !qwen_compact(z->src[1], 2048, 4, t) ||
        !qwen_compact(z->src[2], 4, t, 1))
        return false;
    const float *x = z->src[0]->data, *residual = z->src[1]->data, *post = z->src[2]->data;
    float *out = z->data;
    const int last = 256 * t * (p->ith + 1) / p->nth;
    for (int tile = 256 * t * p->ith / p->nth; tile < last; ++tile) {
        const int k = tile * 32;
        const float scale = post[tile / 64];
        const float *a = x + 2048 * (tile / 256) + (k % 2048);
        for (int j = 0; j < 32; j += 4) {
            const float32x4_t prod = vmulq_n_f32(vld1q_f32(a + j), scale);
            vst1q_f32(out + k + j, vaddq_f32(prod, vld1q_f32(residual + k + j)));
        }
    }
    return true;
}

static bool qwen_hc_pre(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    if (!z->op_params[1] || z->ne[1] < 1 || z->ne[1] > 8) return false;
    const int t = (int)z->ne[1];
    if (!qwen_compact(z, 2048, t, 1) || !qwen_compact(z->src[0], 2048, 4, t) || !qwen_compact(z->src[1], 2048, 4, t))
        return false;
    const float *x = z->src[0]->data, *gate = z->src[1]->data;
    float *out = z->data;
    float scale;
    memcpy(&scale, z->op_params, sizeof(float));
    const int last = 512 * t * (p->ith + 1) / p->nth;
    for (int tile = 512 * t * p->ith / p->nth; tile < last; ++tile) {
        float32x4_t sum = vdupq_n_f32(0.0f);
        const float32x4_t one = vdupq_n_f32(1.0f);
        for (int h = 0; h < 4; ++h) {
            const int i = (4 * (tile / 512) + h) * 2048 + (tile % 512) * 4;
            const float *g = gate + i;
            const float32x4_t e = {expf(-g[0]), expf(-g[1]), expf(-g[2]), expf(-g[3])};
            sum = vfmaq_f32(sum, vld1q_f32(x + i), vdivq_f32(one, vaddq_f32(one, e)));
        }
        vst1q_f32(out + tile * 4, vmulq_n_f32(sum, scale));
    }
    return true;
}

// Replay convolutions materialize a transposed [8192, history + tokens]
// buffer. Workers own contiguous, cache-line-sized groups of output rows.
// Read the tensor's real column stride, including any padding between rows.
static bool qwen_cont_conv(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    const struct ggml_tensor *x = z->src[0];
    const int64_t n = z->ne[0];
    if (((n < 4 || n > 7) && (n < 10 || n > 13)) ||
        !qwen_compact(z, (int)n, 8192, 1) || !x || x->op != GGML_OP_TRANSPOSE ||
        x->type != GGML_TYPE_F32 || !ggml_are_same_shape(x,z) ||
        x->nb[1] != sizeof(float) || x->nb[0] % sizeof(float) || x->nb[0] < 8192*sizeof(float) ||
        (x->buffer && !ggml_backend_buffer_is_host(x->buffer)) ||
        (z->buffer && !ggml_backend_buffer_is_host(z->buffer))) return false;
    const uintptr_t a = (uintptr_t)x->data, b = (uintptr_t)z->data;
    if (a < b + ggml_nbytes(z) && b < a + ggml_nbytes(x)) return false;
    const size_t stride = x->nb[0] / sizeof(float);
    const float * __restrict src = x->data;
    float * __restrict dst = z->data;
    const int first = (256 * p->ith / p->nth) * 32;
    const int last = (256 * (p->ith + 1) / p->nth) * 32;
    // Fixed store widths allow Clang to unroll the channel interleave.
#define QWEN_CONT_COLUMNS(N) \
    case N: \
        for (int r = first; r < last; ++r) { \
            for (int c = 0; c < N; ++c) dst[N*r+c] = src[c*stride + r]; \
        } \
        break
    switch (n) {
        QWEN_CONT_COLUMNS(4);
        QWEN_CONT_COLUMNS(5);
        QWEN_CONT_COLUMNS(6);
        QWEN_CONT_COLUMNS(7);
        QWEN_CONT_COLUMNS(10);
        QWEN_CONT_COLUMNS(11);
        QWEN_CONT_COLUMNS(12);
        QWEN_CONT_COLUMNS(13);
    }
#undef QWEN_CONT_COLUMNS
    return true;
}

#if defined(QWEN_SIM_VERIFY)
#include "FloatPair.h"
#endif

static bool qwen_small_forward(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    switch (z->op) {
#if defined(QWEN_SIM_VERIFY)
    case GGML_OP_MUL_MAT:
        return qwen_pair_float(z, p);
#endif
    case GGML_OP_CONT:
        return qwen_cont_conv(z, p);
    case GGML_OP_MUL:
        return qwen_scale_rows(z, p);
    case GGML_OP_DSV4_HC_POST:
        return qwen_hc_post(z, p);
    case GGML_OP_DSV4_HC_PRE:
        return qwen_hc_pre(z, p);
    default:
        return false;
    }
}
