#pragma once
// Included only by b13721 ggml-cpu.c for the arm64 iOS simulator.
static bool qwen_gate_up(const struct ggml_cgraph * graph, int i, const struct ggml_compute_params * p) {
    if (i + 2 >= graph->n_nodes || graph->nodes[i+1]->op != GGML_OP_MUL_MAT_ID ||
            graph->nodes[i+2]->op != GGML_OP_GLU) return false;
    struct ggml_tensor * a = graph->nodes[i];
    struct ggml_tensor * b = graph->nodes[i+1];
    struct ggml_tensor * z = graph->nodes[i+2];
    const struct ggml_tensor * x = a->src[1];
    const struct ggml_tensor * ids = a->src[2];
    const struct ggml_tensor * wg = a->src[0];
    const struct ggml_tensor * wu = b->src[0];
    const enum ggml_type type = wg->type;
    if (ggml_get_glu_op(z) != GGML_GLU_OP_SWIGLU || z->src[0] != a || z->src[1] != b ||
        b->src[1] != x || b->src[2] != ids || a->src[3] || b->src[3] ||
        x->type != GGML_TYPE_F32 || x->ne[0] != 2048 || ggml_nrows(x) != 1 || !ggml_is_contiguous(x) ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 || ggml_nrows(ids) != 1 ||
        wg->ne[0] != 2048 || wg->ne[1] != 512 || wg->ne[2] != 256 || wg->ne[3] != 1 ||
        wu->type != type || !ggml_are_same_shape(wg, wu) ||
        (type != GGML_TYPE_IQ1_S && type != GGML_TYPE_IQ1_M && type != GGML_TYPE_IQ2_XXS) ||
        !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) ||
        (wg->buffer && !ggml_backend_buffer_is_host(wg->buffer)) ||
        (wu->buffer && !ggml_backend_buffer_is_host(wu->buffer)) ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 ||
        z->ne[0] != 512 || z->ne[1] != 8 || ggml_nrows(z) != 8 || !ggml_is_contiguous(z) ||
        type_traits_cpu[type].vec_dot_type != GGML_TYPE_Q8_K || !p->wdata ||
        p->wsize < ggml_row_size(GGML_TYPE_Q8_K, 2048)) return false;

    const enum ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    const int out[] = { i+2 };
    if (!ggml_can_fuse_subgraph(graph, i, 3, ops, out, 1)) return false;

    int32_t selected[8];
    for (int s = 0; s < 8; ++s) {
        memcpy(selected+s, (const char *)ids->data + s*ids->nb[0], sizeof(int32_t));
        GGML_ASSERT(selected[s] >= -1 && selected[s] < 256);
    }
    enum { height = 64, tiles = 512 / height };
    const ggml_vec_dot_t dot = type_traits_cpu[type].vec_dot;
    // Both projections share the same input. Split the eight Q8_K blocks,
    // then distribute work over the selected experts with a single counter.
    for (int k = p->ith; k < 8; k += p->nth) {
        type_traits_cpu[GGML_TYPE_Q8_K].from_float((const float *)x->data + 256*k,
                (char *)p->wdata + k*ggml_type_size(GGML_TYPE_Q8_K), 256);
    }
    if (p->ith == 0) ggml_threadpool_chunk_set(p->threadpool, p->nth);
    ggml_barrier(p->threadpool);
    for (int k = p->ith; k < 8*tiles; k = ggml_threadpool_chunk_add(p->threadpool, 1)) {
        const int slot = k / tiles, first = (k % tiles)*height, id = selected[slot];
        float * dst = (float *)z->data + slot*512 + first;
        if (id < 0) {
            memset(dst, 0, height*sizeof(float));
            continue;
        }
        const char * gate = (const char *)wg->data + id*wg->nb[2] + first*wg->nb[1];
        const char * up   = (const char *)wu->data + id*wu->nb[2] + first*wu->nb[1];
        float g[height], u[height];
#if defined(QWEN_SIM_IQ1_ROWS)
        if (type == GGML_TYPE_IQ1_S) {
            qwen_iq1_s_rows(height, g, gate, p->wdata);
            qwen_iq1_s_rows(height, u, up, p->wdata);
        } else if (type == GGML_TYPE_IQ1_M) {
            qwen_iq1_m_rows(height, g, gate, p->wdata);
            qwen_iq1_m_rows(height, u, up, p->wdata);
        } else
#endif
#if defined(QWEN_SIM_IQ2_ROWS)
        if (type == GGML_TYPE_IQ2_XXS) {
            qwen_iq2_rows(8, height, g, gate, p->wdata);
            qwen_iq2_rows(8, height, u, up, p->wdata);
        } else
#endif
        for (int r=0; r<height; ++r) {
            dot(2048, g+r, 0, gate + r*wg->nb[1], 0, p->wdata, 0, 1);
            dot(2048, u+r, 0, up   + r*wu->nb[1], 0, p->wdata, 0, 1);
        }
        ggml_vec_swiglu_f32(height, dst, g, u);
    }
    return true;
}
