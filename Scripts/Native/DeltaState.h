#pragma once
// Gated DeltaNet, single-sequence arm64 simulator. Only rewrite a graph
// that commits its one state back to the exact same contiguous input.
// The rest of the graph must consume only the attention scores.
#include <arm_neon.h>

static bool qwen_delta_layout(const struct ggml_tensor *t, int w, int h, int n) {
    return t && t->type == GGML_TYPE_F32 && t->ne[0] == w && t->ne[1] == h &&
           t->ne[2] == n && t->ne[3] == 1 && t->nb[0] == sizeof(float) &&
           (!t->buffer || ggml_backend_buffer_is_host(t->buffer));
}

static const float *qwen_delta_row(const struct ggml_tensor *t, int h, int n) {
    return (const float *)((const char *)t->data + h*t->nb[1] + n*t->nb[2]);
}

// Same four independent accumulators and reduction tree as ggml_vec_dot_f32.
static inline float qwen_delta_reduce(const float32x4_t *v) {
    return vaddvq_f32(vaddq_f32(vaddq_f32(v[0],v[2]), vaddq_f32(v[1],v[3])));
}

// A row of the transposed state is independent of all other rows. Keep a
// small group of rows hot across decay, delta, rank-one update and readout.
static inline void qwen_delta_step(float *s, const float *k, const float *v,
                                   float decay, float beta, const float *q, float *out) {
    const float scale = 1.f / sqrtf(128.f);
    for (int j=0; j<128; ++j, s+=128) {
        float32x4_t acc[4] = {0};
        for (int i=0; i<128; i+=16) {
            for (int c=0; c<4; ++c) {
                float *p = s+i+4*c;
                const float32x4_t x = vmulq_n_f32(vld1q_f32(p),decay);
                vst1q_f32(p,x);
                acc[c] = vfmaq_f32(acc[c], x, vld1q_f32(k+i+4*c));
            }
        }
        const float delta = (v[j] - qwen_delta_reduce(acc))*beta;
        float32x4_t sum[4] = {0};
        for (int i=0; i<128; i+=16) {
            for (int c=0; c<4; ++c) {
                float *p = s+i+4*c;
                const float32x4_t x = vfmaq_n_f32(vld1q_f32(p),vld1q_f32(k+i+4*c),delta);
                vst1q_f32(p,x);
                if (q) sum[c] = vfmaq_f32(sum[c], x, vld1q_f32(q+i+4*c));
            }
        }
        if (q) out[j] = qwen_delta_reduce(sum)*scale;
    }
}

// Two new tokens share the same 128x128 state. Run both token updates
// on a row before advancing to the next. Keep all reductions in the same
// four lanes and the same order as qwen_delta_step.
static inline void qwen_delta_pair(const float *src, float *dst,
                                   const float *k0, const float *v0, const float *q0, float d0, float b0,
                                   const float *k1, const float *v1, const float *q1, float d1, float b1,
                                   float *out) {
    const float scale = 1.f / sqrtf(128.f);
    for (int j = 0; j < 128; ++j, src += 128, dst += 128) {
        float32x4_t row[32], dot0[4] = {0}, dot1[4] = {0};
        float32x4_t sum0[4] = {0}, sum1[4] = {0};
        for (int r = 0; r < 32; r += 4) for (int c = 0; c < 4; ++c) {
            const int i = r + c;
            const float32x4_t a = vmulq_n_f32(vld1q_f32(src + i*4), d0);
            row[i] = a;
            dot0[c] = vfmaq_f32(dot0[c], a, vld1q_f32(k0 + i*4));
        }
        const float update0 = (v0[j] - qwen_delta_reduce(dot0))*b0;
        for (int r = 0; r < 32; r += 4) for (int c = 0; c < 4; ++c) {
            const int i = r + c;
            const float32x4_t a = vfmaq_n_f32(row[i], vld1q_f32(k0 + i*4), update0);
            sum0[c] = vfmaq_f32(sum0[c], a, vld1q_f32(q0 + i*4));
            const float32x4_t b = vmulq_n_f32(a, d1);
            row[i] = b;
            dot1[c] = vfmaq_f32(dot1[c], b, vld1q_f32(k1 + i*4));
        }
        out[j] = qwen_delta_reduce(sum0)*scale;
        const float update1 = (v1[j] - qwen_delta_reduce(dot1))*b1;
        for (int r = 0; r < 32; r += 4) for (int c = 0; c < 4; ++c) {
            const int i = r + c;
            const float32x4_t b = vfmaq_n_f32(row[i], vld1q_f32(k1 + i*4), update1);
            vst1q_f32(dst + i*4, b);
            sum1[c] = vfmaq_f32(sum1[c], b, vld1q_f32(q1 + i*4));
        }
        out[4096 + j] = qwen_delta_reduce(sum1)*scale;
    }
}

static bool qwen_delta_state(const struct ggml_cgraph *g, int i, const struct ggml_compute_params *p) {
    if (p->use_ref || i+4>=g->n_nodes) return false;
    struct ggml_tensor *z = g->nodes[i];
    const struct ggml_tensor *view=g->nodes[i+1], *dest=g->nodes[i+2], *copy=g->nodes[i+3];
    if (z->op!=GGML_OP_GATED_DELTA_NET || z->type!=GGML_TYPE_F32 || z->op_params[0]!=1 ||
        view->op!=GGML_OP_VIEW || dest->op!=GGML_OP_VIEW || copy->op!=GGML_OP_CPY ||
        !(copy->flags & GGML_TENSOR_FLAG_COMPUTE) || (view->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        view->src[0]!=z || copy->src[0]!=view || copy->src[1]!=dest ||
        !ggml_node_has_n_uses(g,i,2) || ggml_node_get_use_count(g,i+1)!=1 ||
        !ggml_is_contiguous(z) || !ggml_is_contiguous(view) || !ggml_is_contiguous(dest) ||
        view->type!=GGML_TYPE_F32 || dest->type!=GGML_TYPE_F32 || copy->type!=GGML_TYPE_F32) return false;
    const struct ggml_tensor *q=z->src[0], *k=z->src[1], *v=z->src[2], *gate=z->src[3],
                             *beta=z->src[4], *state=z->src[5];
    if (v->ne[2]<1 || v->ne[2]>8) return false;
    const int n=(int)v->ne[2];
    enum { state_floats=128*128*32 };
    if (!qwen_delta_layout(q,128,16,n) || !qwen_delta_layout(k,128,16,n) ||
        !qwen_delta_layout(v,128,32,n) || !qwen_delta_layout(gate,1,32,n) ||
        !qwen_delta_layout(beta,1,32,n) || !qwen_delta_layout(state,128,128,32) ||
        !ggml_is_contiguous(state) || ggml_nelements(dest)!=state_floats ||
        ggml_nelements(view)!=state_floats || ggml_nelements(z)!=state_floats+n*4096 ||
        view->data!=(float *)z->data+n*4096 || dest->data!=state->data || copy->data!=state->data) return false;
    // The second consumer may follow the pending-token cache writes.
    bool scores=false;
    for (int j=i+4;j<g->n_nodes && j<i+64;++j) {
        const struct ggml_tensor *a=g->nodes[j];
        if (a->src[0]==z && a->op==GGML_OP_VIEW && a->data==z->data &&
            ggml_nbytes(a)==n*4096*sizeof(float)) { scores=true; break; }
    }
    if (!scores) return false;
    const struct ggml_tensor *pk=z->src[6], *pv=z->src[7], *pg=z->src[8], *nr=z->src[9];
    const int pending=z->op_params[1];
    const bool keep=pk && z->op_params[2]!=0;
    int replay=0;
    if (pk) {
        if (pending<1 || pending>8 || !qwen_delta_layout(pk,128,16,pending) ||
            !qwen_delta_layout(pv,128,32,pending) || !qwen_delta_layout(pg,1,32,pending*2) ||
            !nr || nr->type!=GGML_TYPE_I32 || ggml_nelements(nr)!=1) return false;
        memcpy(&replay, nr->data, sizeof(replay));
        if (replay<0 || replay>pending) return false;
    } else if (pending!=0 || pv || pg || nr) return false;
    // No other input may alias the in-place state. This includes replay
    // controls, which are read by every worker before its first update.
    const uintptr_t s0=(uintptr_t)state->data, s1=s0+state_floats*sizeof(float);
    for (int r=0;r<=10;++r) {
        const struct ggml_tensor *a=r==10?z:z->src[r];
        if (r==5 || !a) continue;
        const uintptr_t u=(uintptr_t)a->data;
        if (u<s1 && u+ggml_nbytes(a)>s0) return false;
    }
    if (p->ith==0) ggml_threadpool_chunk_set(p->threadpool,p->nth);
    ggml_barrier(p->threadpool);
    for (int h=p->ith;h<32;h=ggml_threadpool_chunk_add(p->threadpool,1)) {
        const int hq=h%16;
        float *s=(float *)state->data+16384*h;
        for (int t=0;t<replay;++t) {
            qwen_delta_step(s,qwen_delta_row(pk,hq,t),qwen_delta_row(pv,h,t),
                            expf(*qwen_delta_row(pg,h,t)),*qwen_delta_row(pg,h,t+pending),NULL,NULL);
        }
        if (n == 2) {
            // With keep enabled, the only committed state is the one after replay.
            float *dst = keep ? (float *)view->data + 16384*h : s;
            qwen_delta_pair(s, dst,
                qwen_delta_row(k,hq,0), qwen_delta_row(v,h,0), qwen_delta_row(q,hq,0),
                expf(*qwen_delta_row(gate,h,0)), *qwen_delta_row(beta,h,0),
                qwen_delta_row(k,hq,1), qwen_delta_row(v,h,1), qwen_delta_row(q,hq,1),
                expf(*qwen_delta_row(gate,h,1)), *qwen_delta_row(beta,h,1),
                (float *)z->data + h*128);
            continue;
        }
        if (keep) {
            // Rollback can drop any suffix. Only replayed tokens belong in
            // the persistent cache, new tokens evolve on private scratch.
            float *tmp=(float *)view->data+16384*h;
            memcpy(tmp,s,16384*sizeof(float));
            s=tmp;
        }
        for (int t=0;t<n;++t) {
            qwen_delta_step(s,qwen_delta_row(k,hq,t),qwen_delta_row(v,h,t),
                            expf(*qwen_delta_row(gate,h,t)),*qwen_delta_row(beta,h,t),
                            qwen_delta_row(q,hq,t),(float *)z->data+t*4096+h*128);
        }
    }
    return true;
}
