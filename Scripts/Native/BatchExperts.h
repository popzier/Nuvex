#pragma once
// Included in b13721 ggml-cpu.c on arm64 simulators. Group slots by expert
// before scheduling, so multiple tokens routed to the same expert consume
// each weight tile while it is hot. Keep b13721's original per-row dot order.
#if defined(QWEN_SIM_IQ2_ROWS)
extern void qwen_iq2_rows(int nb, int nr, float *dst, const void *vx, const void *vy);
#endif

#if defined(QWEN_SIM_IQ2_SHARED)
extern void qwen_iq2_xxs_shared(int nb, int nr, float *dst0, float *dst1, const void *vx, const void *vy0, const void *vy1);
extern void qwen_iq2_xs_shared(int nb, int nr, float *dst0, float *dst1, const void *vx, const void *vy0, const void *vy1);
extern void qwen_iq2_xs_rows(int nb, int nr, float *dst, const void *vx, const void *vy);
#endif

#if defined(QWEN_SIM_IQ1_ROWS)
extern void qwen_iq1_s_rows(int nr, float *dst, const void *vx, const void *vy);
extern void qwen_iq1_m_rows(int nr, float *dst, const void *vx, const void *vy);
extern void qwen_iq1_s_shared(int nr, float *dst0, float *dst1, const void *vx, const void *vy0, const void *vy1);
extern void qwen_iq1_m_shared(int nr, float *dst0, float *dst1, const void *vx, const void *vy0, const void *vy1);
#endif

#if defined(QWEN_SIM_MULTI_EXPERT)
extern void qwen_iq1_s_multi(int nr, int count, float *const *dst, const void *vx, const void *const *vy);
extern void qwen_iq1_m_multi(int nr, int count, float *const *dst, const void *vx, const void *const *vy);
extern void qwen_iq2_xxs_multi(int nb, int nr, int count, float *const *dst, const void *vx, const void *const *vy);
#endif

struct qwen_routes {
    int count;
    int16_t experts[64];
    int8_t head[257]; // index 0 represents disabled expert -1
    int8_t next[64];  // flat token*8 + slot, linked within each expert
};

static bool qwen_routes_init(struct qwen_routes * routes, const struct ggml_tensor * ids, int nt) {
    if (ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 || ids->ne[1] != nt ||
            ids->ne[2] != 1 || ids->ne[3] != 1) return false;
    routes->count = 0;
    memset(routes->head, -1, sizeof(routes->head));
    for (int t = 0; t < nt; ++t) {
        for (int s = 0; s < 8; ++s) {
            int32_t expert;
            memcpy(&expert, (const char *) ids->data + t*ids->nb[1] + s*ids->nb[0], sizeof(expert));
            if (expert < -1 || expert >= 256) return false;
            const int row = t*8 + s;
            if (routes->head[expert+1] < 0) routes->experts[routes->count++] = (int16_t) expert;
            routes->next[row] = routes->head[expert+1];
            routes->head[expert+1] = (int8_t) row;
        }
    }
    return true;
}

static bool qwen_batch_weights(const struct ggml_tensor * w, int width, int rows) {
    return w->ne[0] == width && w->ne[1] == rows && w->ne[2] == 256 && w->ne[3] == 1 &&
           ggml_is_contiguous(w) && (!w->buffer || ggml_backend_buffer_is_host(w->buffer)) &&
           type_traits_cpu[w->type].vec_dot_type == GGML_TYPE_Q8_K;
}

static bool qwen_batch_gate(const struct ggml_cgraph * graph, int i, const struct ggml_compute_params * p) {
    if (p->use_ref || i + 2 >= graph->n_nodes || graph->nodes[i]->op != GGML_OP_MUL_MAT_ID ||
            graph->nodes[i+1]->op != GGML_OP_MUL_MAT_ID || graph->nodes[i+2]->op != GGML_OP_GLU) return false;
    const struct ggml_tensor * a = graph->nodes[i];
    const struct ggml_tensor * b = graph->nodes[i+1];
    struct ggml_tensor * z = graph->nodes[i+2];
    const struct ggml_tensor * x = a->src[1];
    const struct ggml_tensor * wg = a->src[0];
    const struct ggml_tensor * wu = b->src[0];
    const enum ggml_type type = wg->type;
    if (x->ne[2] < 2 || x->ne[2] > 8 ||
            x->type != GGML_TYPE_F32 || x->ne[0] != 2048 || x->ne[1] != 1 || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || !p->wdata ||
            ggml_get_glu_op(z) != GGML_GLU_OP_SWIGLU || z->src[0] != a || z->src[1] != b ||
            b->src[1] != x || b->src[2] != a->src[2] || a->src[3] || b->src[3] ||
            a->src[4] || b->src[4] ||
            (type != GGML_TYPE_IQ1_S && type != GGML_TYPE_IQ1_M && type != GGML_TYPE_IQ2_XXS) ||
            wu->type != type || !qwen_batch_weights(wg, 2048, 512) || !qwen_batch_weights(wu, 2048, 512) ||
            a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 ||
            z->ne[0] != 512 || z->ne[1] != 8 || z->ne[2] != x->ne[2] || z->ne[3] != 1 ||
            !ggml_is_contiguous(z)) return false;
    const enum ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    const int out[] = { i+2 };
    if (!ggml_can_fuse_subgraph(graph, i, 3, ops, out, 1)) return false;

    const int nt = (int) x->ne[2];
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_K, 2048);
    struct qwen_routes routes;
    if (p->wsize < nt*stride || !qwen_routes_init(&routes, a->src[2], nt)) return false;
    // One Q8_K vector per token for both projections and all eight slots.
    // Each worker owns whole 256-element blocks, even for a strided input.
    const ggml_from_float_t quantize = type_traits_cpu[GGML_TYPE_Q8_K].from_float;
    for (int k = p->ith; k < nt*8; k += p->nth) {
        const float * src = (const float *) ((const char *) x->data + (k/8)*x->nb[2]);
        quantize(src + (k%8)*256, (char *) p->wdata + k*(stride/8), 256);
    }
    if (p->ith == 0) ggml_threadpool_chunk_set(p->threadpool, p->nth);
    ggml_barrier(p->threadpool);

    const ggml_vec_dot_t dot = type_traits_cpu[type].vec_dot;
    enum { height = 64, tiles = 512/height };
    for (int k = p->ith; k < routes.count*tiles; k = ggml_threadpool_chunk_add(p->threadpool, 1)) {
        // Rotate across experts for large batches so long chains of
        // repeated slots are spread across workers throughout the queue.
#if defined(QWEN_SIM_MULTI_EXPERT)
        const bool rotate = nt >= 3;
#else
        const bool rotate = false;
#endif
        const int expert = routes.experts[rotate ? k%routes.count : k/tiles];
        const int first = (rotate ? k/routes.count : k%tiles)*height;
        for (int row = routes.head[expert+1]; row >= 0; row = routes.next[row]) {
            float * dst = (float *) z->data + row*512 + first;
            if (expert < 0) {
                memset(dst, 0, height*sizeof(float));
                continue;
            }
            const char * input = (const char *) p->wdata + (row/8)*stride;
            const char * gate = (const char *) wg->data + expert*wg->nb[2] + first*wg->nb[1];
            const char * up   = (const char *) wu->data + expert*wu->nb[2] + first*wu->nb[1];
            float g[height], u[height];
#if defined(QWEN_SIM_MULTI_EXPERT)
            // Reuse each unpacked block for up to four slots. Gate and up
            // share the quantized token, but retain separate intermediates.
            const int second = routes.next[row];
            if (second >= 0 && routes.next[second] >= 0) {
                const int third = routes.next[second], fourth = routes.next[third];
                const int n = fourth >= 0 ? 4 : 3;
                const int slots[4] = {row, second, third, fourth};
                float gate_tmp[4][height], up_tmp[4][height];
                float *gout[4], *uout[4];
                const void *inputs[4];
                for (int j = 0; j < n; ++j) {
                    gout[j] = gate_tmp[j];
                    uout[j] = up_tmp[j];
                    inputs[j] = (const char *)p->wdata + (slots[j]/8)*stride;
                }
                if (type == GGML_TYPE_IQ1_S) {
                    qwen_iq1_s_multi(height, n, gout, gate, inputs);
                    qwen_iq1_s_multi(height, n, uout, up, inputs);
                } else if (type == GGML_TYPE_IQ1_M) {
                    qwen_iq1_m_multi(height, n, gout, gate, inputs);
                    qwen_iq1_m_multi(height, n, uout, up, inputs);
                } else {
                    qwen_iq2_xxs_multi(8, height, n, gout, gate, inputs);
                    qwen_iq2_xxs_multi(8, height, n, uout, up, inputs);
                }
                for (int j = 0; j < n; ++j) {
                    ggml_vec_swiglu_f32(height, (float *)z->data + slots[j]*512 + first, gout[j], uout[j]);
                }
                row = slots[n-1];
                continue;
            }
#endif
#if defined(QWEN_SIM_IQ1_ROWS)
            // The linked list contains only this expert's slots. Consume two
            // at once, even if they refer to the same input token.
            const int other = routes.next[row];
            if (other >= 0 && (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M)) {
                float g2[height], u2[height];
                const char *input2 = (const char *)p->wdata + (other/8)*stride;
                float *dst2 = (float *)z->data + other*512 + first;
                if (type == GGML_TYPE_IQ1_S) {
                    qwen_iq1_s_shared(height, g, g2, gate, input, input2);
                    qwen_iq1_s_shared(height, u, u2, up, input, input2);
                } else {
                    qwen_iq1_m_shared(height, g, g2, gate, input, input2);
                    qwen_iq1_m_shared(height, u, u2, up, input, input2);
                }
                ggml_vec_swiglu_f32(height, dst, g, u);
                ggml_vec_swiglu_f32(height, dst2, g2, u2);
                row = other; // Loop increment advances past both slots.
                continue;
            }
            if (type == GGML_TYPE_IQ1_S) {
                qwen_iq1_s_rows(height, g, gate, input);
                qwen_iq1_s_rows(height, u, up, input);
            } else if (type == GGML_TYPE_IQ1_M) {
                qwen_iq1_m_rows(height, g, gate, input);
                qwen_iq1_m_rows(height, u, up, input);
            } else
#endif
#if defined(QWEN_SIM_IQ2_ROWS)
            if (type == GGML_TYPE_IQ2_XXS) {
#if defined(QWEN_SIM_IQ2_SHARED)
                // Gate and up share one activation per input token.
                const int partner = routes.next[row];
                if (partner >= 0) {
                    const char *input2 = (const char *)p->wdata + (partner/8)*stride;
                    float *dst2 = (float *)z->data + partner*512 + first;
                    float g2[height], u2[height];
                    qwen_iq2_xxs_shared(8, height, g, g2, gate, input, input2);
                    qwen_iq2_xxs_shared(8, height, u, u2, up, input, input2);
                    ggml_vec_swiglu_f32(height, dst, g, u);
                    ggml_vec_swiglu_f32(height, dst2, g2, u2);
                    row = partner;
                    continue;
                }
#endif
                qwen_iq2_rows(8, height, g, gate, input);
                qwen_iq2_rows(8, height, u, up, input);
            } else
#endif
            for (int r = 0; r < height; ++r) {
                dot(2048, g+r, 0, gate + r*wg->nb[1], 0, input, 0, 1);
                dot(2048, u+r, 0, up   + r*wu->nb[1], 0, input, 0, 1);
            }
            ggml_vec_swiglu_f32(height, dst, g, u);
        }
    }
    return true;
}

static bool qwen_batch_down(struct ggml_tensor * node, const struct ggml_compute_params * p) {
    if (p->use_ref || node->op != GGML_OP_MUL_MAT_ID || node->src[3] || node->src[4] || !p->wdata) return false;
    const struct ggml_tensor * w = node->src[0];
    const struct ggml_tensor * x = node->src[1];
    if ((w->type != GGML_TYPE_IQ2_XXS && w->type != GGML_TYPE_IQ2_XS) ||
            !qwen_batch_weights(w, 512, 2048) ||
            x->type != GGML_TYPE_F32 || x->ne[0] != 512 || x->ne[1] != 8 ||
            x->ne[2] < 1 || x->ne[2] > 8 || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
            node->type != GGML_TYPE_F32 || node->ne[0] != 2048 || node->ne[1] != 8 ||
            node->ne[2] != x->ne[2] || node->ne[3] != 1 || !ggml_is_contiguous(node)) return false;
    const int nt = (int) x->ne[2];
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_K, 512);
    struct qwen_routes routes;
    if (p->wsize < nt*8*stride || !qwen_routes_init(&routes, node->src[2], nt)) return false;

    // Down activations differ by slot, even when multiple slots share an ID.
    const ggml_from_float_t quantize = type_traits_cpu[GGML_TYPE_Q8_K].from_float;
    for (int row = p->ith; row < nt*8; row += p->nth) {
        const char * src = (const char *) x->data + (row/8)*x->nb[2] + (row%8)*x->nb[1];
        quantize((const float *) src, (char *) p->wdata + row*stride, 512);
    }
    if (p->ith == 0) ggml_threadpool_chunk_set(p->threadpool, p->nth);
    ggml_barrier(p->threadpool);

    const ggml_vec_dot_t dot = type_traits_cpu[w->type].vec_dot;
    enum { height = 256, tiles = 2048/height };
    for (int k = p->ith; k < routes.count*tiles; k = ggml_threadpool_chunk_add(p->threadpool, 1)) {
        // Rotate across experts for large batches so long chains of
        // repeated slots are spread across workers throughout the queue.
#if defined(QWEN_SIM_MULTI_EXPERT)
        const bool rotate = nt >= 3;
#else
        const bool rotate = false;
#endif
        const int expert = routes.experts[rotate ? k%routes.count : k/tiles];
        const int first = (rotate ? k/routes.count : k%tiles)*height;
        for (int row = routes.head[expert+1]; row >= 0; row = routes.next[row]) {
            float * dst = (float *) node->data + row*2048 + first;
            if (expert < 0) {
                memset(dst, 0, height*sizeof(float));
                continue;
            }
            const char * input = (const char *) p->wdata + row*stride;
            const char * weight = (const char *) w->data + expert*w->nb[2] + first*w->nb[1];
#if defined(QWEN_SIM_IQ2_SHARED)
            // Down uses a separate activation per slot, including repeated IDs.
            const int partner = routes.next[row];
#if defined(QWEN_SIM_MULTI_EXPERT)
            // Each down row needs its own SwiGLU result, even for two
            // occurrences of an expert inside the same token.
            if (w->type == GGML_TYPE_IQ2_XXS && partner >= 0 && routes.next[partner] >= 0) {
                const int third = routes.next[partner], fourth = routes.next[third];
                const int n = fourth >= 0 ? 4 : 3;
                const int slots[4] = {row, partner, third, fourth};
                float *outputs[4];
                const void *inputs[4];
                for (int j = 0; j < n; ++j) {
                    outputs[j] = (float *)node->data + slots[j]*2048 + first;
                    inputs[j] = (const char *)p->wdata + slots[j]*stride;
                }
                qwen_iq2_xxs_multi(2, height, n, outputs, weight, inputs);
                row = slots[n-1];
                continue;
            }
#endif
            if (partner >= 0) {
                const char *input2 = (const char *)p->wdata + partner*stride;
                float *dst2 = (float *)node->data + partner*2048 + first;
                if (w->type == GGML_TYPE_IQ2_XXS)
                    qwen_iq2_xxs_shared(2, height, dst, dst2, weight, input, input2);
                else
                    qwen_iq2_xs_shared(2, height, dst, dst2, weight, input, input2);
                row = partner;
                continue;
            }
            if (w->type == GGML_TYPE_IQ2_XS) {
                qwen_iq2_xs_rows(2, height, dst, weight, input);
                continue;
            }
#endif
#if defined(QWEN_SIM_IQ2_ROWS)
            if (w->type == GGML_TYPE_IQ2_XXS) {
                qwen_iq2_rows(2, height, dst, weight, input);
                continue;
            }
#endif
            for (int r = 0; r < height; ++r) {
                dot(512, dst+r, 0, weight + r*w->nb[1], 0, input, 0, 1);
            }
        }
    }
    return true;
}
