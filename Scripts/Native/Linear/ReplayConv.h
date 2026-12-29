#pragma once
// b13721 arm64 simulator, directly after the existing qwen_v16_silu helper.
#ifdef QWEN_TEST_REPLAY_CONV
void qwen_test_replay_conv(int worker);
#endif

// The graph allocator may recycle cols after CONT. Equal channel offsets
// in a compact input are safe because one worker owns all times of a channel
// and loads all of them before its first store. Reject any other overlap.
static bool qwen_conv_alias_ok(const struct ggml_tensor *x, const struct ggml_tensor *out) {
    if (!qwen_v16_overlap(x, out)) return true;
    const size_t pitch = 8192 * sizeof(float);
    return x->nb[0] == pitch && (uintptr_t)x->data % pitch == (uintptr_t)out->data % pitch;
}

static inline bool qwen_replay_conv(const struct ggml_cgraph *g, int i, const struct ggml_compute_params *p) {
#pragma clang fp contract(off)
    if (p->nth != 8 || p->use_ref || i+2 >= g->n_nodes) return false;
    const struct ggml_tensor *u = g->nodes[i], *z = g->nodes[i+1], *y = g->nodes[i+2];
    const struct ggml_tensor *x = u->src[0], *w = z->src[1];
    if (u->op != GGML_OP_CONT || z->op != GGML_OP_SSM_CONV || y->op != GGML_OP_UNARY ||
        z->src[0] != u || y->src[0] != z || ggml_get_unary_op(y) != GGML_UNARY_OP_SILU ||
        !(u->flags & GGML_TENSOR_FLAG_COMPUTE) || z->ne[1] < 1 || z->ne[1] > 4 ||
        !qwen_v16_host(x) || !qwen_v16_host(u) || !qwen_v16_host(w) ||
        !qwen_v16_host(z) || !qwen_v16_host(y)) return false;
    const int rows = (int)z->ne[1];
    const enum ggml_op ops[] = { GGML_OP_SSM_CONV, GGML_OP_UNARY };
    if (!qwen_compact(u,rows+3,8192,1) || !qwen_compact(w,4,8192,1) ||
        !qwen_compact(z,8192,rows,1) || !qwen_compact(y,8192,rows,1) ||
        x->op != GGML_OP_TRANSPOSE || x->type != GGML_TYPE_F32 || !ggml_are_same_shape(x,u) ||
        x->nb[1] != sizeof(float) || x->nb[0] < 8192*sizeof(float) || x->nb[0] % sizeof(float) ||
        !ggml_node_has_n_uses(g,i,1) || !ggml_can_fuse(g,i+1,ops,2) ||
        qwen_v16_overlap(x,u) || qwen_v16_overlap(w,u) || qwen_v16_overlap(u,z) ||
        qwen_v16_overlap(w,z) || qwen_v16_overlap(w,y) ||
        (z->data != y->data && qwen_v16_overlap(z,y)) ||
        !qwen_conv_alias_ok(x,z) || !qwen_conv_alias_ok(x,y)) return false;

    // b13721's arm64 Simulator nc=4 path rounds the four FP32 products
    // before adding them to +0 in tap order. Only the <4 tail uses FMADD.
    // Vector lanes here are channels. Do not fuse or reassociate these sums.
    const size_t pitch = x->nb[0]/sizeof(float);
    const int start = p->ith * 1024;
    const float *src = (const float *)x->data + start;
    const float *weight = (const float *)w->data + start*4;
    float *conv = (float *)z->data + start;
    float *dst = (float *)y->data + start;
#define QWEN_REPLAY_CONV(N) \
    case N: \
        for (int j=0; j<1024; j+=4) { \
            const float32x4x4_t taps = vld4q_f32(weight+4*j); \
            float32x4_t v[N+3]; \
            for (int t=0; t<N+3; ++t) v[t] = vld1q_f32(src+pitch*t+j); \
            for (int t=0; t<N; ++t) { \
                float32x4_t sum = vdupq_n_f32(0.f); \
                for (int k=0; k<4; ++k) sum = vaddq_f32(sum, vmulq_f32(v[t+k], taps.val[k])); \
                vst1q_f32(conv+8192*t+j, sum); \
            } \
        } \
        break
    switch (rows) {
        QWEN_REPLAY_CONV(1);
        QWEN_REPLAY_CONV(2);
        QWEN_REPLAY_CONV(3);
        QWEN_REPLAY_CONV(4);
    }
#undef QWEN_REPLAY_CONV
    for (int t=0; t<rows; ++t) ggml_vec_silu_f32(1024,dst+t*8192,conv+t*8192);
#ifdef QWEN_TEST_REPLAY_CONV
    qwen_test_replay_conv(p->ith);
#endif
    return true;
}
