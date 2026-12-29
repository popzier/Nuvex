#pragma once
#include "ExactProjection.h"

static bool qwen_pair_float(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    const struct ggml_tensor *w = z->src[0], *x = z->src[1];
    const int64_t rows = z->ne[1];
    if (p->nth != 8 || !w || !x || z->src[2]) return false;
    bool valid_rows = rows == 2 || ((rows == 3 || rows == 4) && qwen_depth_enabled(p->threadpool));
#ifdef QWEN_WIDE
    if (rows > 4 && rows <= 8) valid_rows = qwen_wide_enabled(p->threadpool, (int)rows);
#endif
    if (!valid_rows ||
        (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16) ||
        ggml_get_op_params_i32(z, 1) != 0) return false;
    const bool bf = w->type == GGML_TYPE_BF16;
    const int64_t m = z->ne[0];
    if ((bf ? (m != 128 && m != 512 && m != 2048 && m != 8192) : m != 256) ||
        w->ne[0] != 2048 || w->ne[1] != m || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous(w) || !qwen_compact(x, 2048, rows, 1) || !qwen_compact(z, (int)m, rows, 1) ||
        (w->buffer && !ggml_backend_buffer_is_host(w->buffer)) ||
        (x->buffer && !ggml_backend_buffer_is_host(x->buffer)) ||
        (z->buffer && !ggml_backend_buffer_is_host(z->buffer)) ||
        qwen_ranges_overlap(w->data, ggml_nbytes(w), z->data, ggml_nbytes(z)) ||
        qwen_ranges_overlap(x->data, ggml_nbytes(x), z->data, ggml_nbytes(z))) return false;

    float *out = z->data;
    if (!bf && rows == 3) {
        for (int r = p->ith*32; r < (p->ith+1)*32; r += 2)
            qwen_router_three((const float *)w->data + r*2048, x->data, out+r, (int)m);
    } else if (!bf) {
        for (int r = p->ith*32; r < (p->ith+1)*32; r += 2)
            // An odd tail reuses the previous row on its owning worker.
            for (int k = 0; k < rows; k += 2) {
                const int t = k+1 < rows ? k : k-1;
                qwen_router_two((const float *)w->data + r*2048,
                                (const float *)x->data + t*2048, out+t*m+r, (int)m);
            }
    } else {
        if (!p->wdata || p->wsize < rows*2048*sizeof(ggml_bf16_t)) return false;
        ggml_bf16_t *in = p->wdata;
        const int count = 256*(int)rows, start = count*p->ith;
        ggml_fp32_to_bf16_row((const float *)x->data+start, in+start, count);
        // Borrow surplus scratch already reserved by the same graph.
        // Each worker writes a disjoint slice and its own validation flag.
        const size_t n = (size_t)rows * 2048;
        double *wide = NULL;
        int *flags = NULL;
        if (rows <= 4 && (uintptr_t)in % _Alignof(double) == 0 &&
            p->wsize >= n*(sizeof(*in)+sizeof(double)) + 8*sizeof(int)) {
            wide = (double *)(in+n);
            flags = (int *)(wide+n);
            flags[p->ith] = qwen_bf_expand(in+start, wide+start, count);
        }
        if (p->ith == 0) ggml_threadpool_chunk_set(p->threadpool, 8);
        ggml_barrier(p->threadpool);
        if (wide) {
            for (int k = 0; k < 8; ++k) if (!flags[k]) wide = NULL;
        }
#ifdef QWEN_TEST_BF_EXPAND
        extern void qwen_test_bf_expand(int width, int available);
        if (p->ith == 0) qwen_test_bf_expand((int)rows, wide != NULL);
#endif
        const int tile = m < 512 ? 16 : 32;
        for (int i = p->ith; i < m/tile; i = ggml_threadpool_chunk_add(p->threadpool, 1)) {
            if (wide) {
                qwen_bf_tile((const ggml_bf16_t *)w->data + tile*i*2048, in, wide,
                             out+tile*i, (int)m, (int)rows, tile);
                continue;
            }
            for (int r = tile*i; r < tile*(i+1); r += 2)
                // An odd tail reuses the previous row on its owning worker.
                for (int k = 0; k < rows; k += 2) {
                    const int t = k+1 < rows ? k : k-1;
                    qwen_bf_two((const ggml_bf16_t *)w->data + r*2048, in+t*2048, out+t*m+r, (int)m);
                }
        }
    }
    return true;
}
