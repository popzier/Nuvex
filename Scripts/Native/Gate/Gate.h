#pragma once
// Linear simulator graph. Keep the original node boundaries and poll sites.
#include "Exp.h"
#ifdef QWEN_GATE_TRIAL
// Only the single-caller simulator harness changes mode between replies.
static int qg_bits;
void qwen_gate_switch(int mode);
void qwen_gate_switch(int mode) { qg_bits = mode; }
#else
enum { qg_bits = QWEN_GATE_MODE };
#endif
#if defined(QWEN_GATE_TEST)
void qwen_gate_test(int worker, int kind);
#define QG_COUNT(kind) qwen_gate_test(p->ith, kind)
#elif defined(QWEN_GATE_STATS)
static int qg_counts[4];
#define QG_COUNT(kind) do { if (p->ith == 0) ++qg_counts[kind]; } while (0)
#else
#define QG_COUNT(kind) ((void)0)
#endif

static inline float32x4_t qg_sigmoid(const float *e) {
    const float32x4_t one = vdupq_n_f32(1.f);
    return vdivq_f32(one, vaddq_f32(one, vld1q_f32(e)));
}

static bool qg_pre(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    const struct ggml_tensor *x = z->src[0], *g = z->src[1];
    if (!z->op_params[1] || z->ne[1] < 1 || z->ne[1] > 4 || !qwen_v16_host(g)) return false;
    const int t = (int)z->ne[1];
    if (!qwen_compact(z,2048,t,1) || !qwen_compact(x,2048,4,t) || !qwen_compact(g,2048,4,t) ||
        qwen_v16_overlap(x,z) || qwen_v16_overlap(g,z)) return false;
    QG_COUNT(0);
    float scale;
    memcpy(&scale, z->op_params, sizeof(float));
    // One worker owns a contiguous slab of each stream. There is no
    // reduction across workers. Preserve the four FMAs and final scale.
    const int span = 256*t;
    for (int row = 0; row < t; ++row) {
        const int lo = p->ith*span > row*2048 ? p->ith*span - row*2048 : 0;
        const int hi = (p->ith+1)*span < (row+1)*2048 ? (p->ith+1)*span - row*2048 : 2048;
        for (int j = lo; j < hi; j += 128) {
            const int off = row*8192+j;
            float e[4][128];
            for (int h=0; h<4; ++h)
                for (int i=0; i<128; i+=16)
                    qg_exp16((const float *)g->data + off+h*2048+i, e[h]+i);
            for (int i=0; i<128; i+=4) {
                float32x4_t sum = vdupq_n_f32(0.f);
                for (int h=0; h<4; ++h) {
                    const float *a = (const float *)x->data + off+h*2048+i;
                    sum = vfmaq_f32(sum, vld1q_f32(a), qg_sigmoid(e[h]+i));
                }
                vst1q_f32((float *)z->data + row*2048+j+i, vmulq_n_f32(sum,scale));
            }
        }
    }
    return true;
}

static bool qg_activation(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    const struct ggml_tensor *x = z->src[0];
    if (ggml_get_unary_op(z) != GGML_UNARY_OP_SIGMOID || x->type != GGML_TYPE_F32 ||
        !((z->ne[0]==128 && z->ne[1]==32) || (z->ne[0]==256 && z->ne[1]==16)) ||
        z->ne[2]<1 || z->ne[2]>4 || z->ne[3]!=1 || !ggml_are_same_shape(x,z) ||
        x->nb[0]!=sizeof(float) || x->nb[1]%sizeof(float) || x->nb[2]%sizeof(float) ||
        (qwen_v16_overlap(x,z) && (x->data!=z->data || !ggml_is_contiguous(x)))) return false;
    QG_COUNT(1);
    const int w = (int)z->ne[0], h = (int)z->ne[1], part = h*(int)z->ne[2]/8;
    for (int j=p->ith*part; j<(p->ith+1)*part; ++j) {
        const float *src = (const float *)x->data + ((j%h)*x->nb[1]+(j/h)*x->nb[2])/sizeof(float);
        float *dst = (float *)z->data + j*w;
        float e[256];
        for (int i=0; i<w; i+=16) qg_exp16(src+i,e+i);
        for (int i=0; i<w; i+=4) vst1q_f32(dst+i,qg_sigmoid(e+i));
    }
    return true;
}

static bool qg_copy(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    const struct ggml_tensor *x=z->src[0], *y=z->src[1];
    if ((z->ne[0]!=8192 && z->ne[0]!=16384) || z->ne[2]!=1 || z->ne[3]!=1 ||
        !qwen_v16_host(y) || x->type!=GGML_TYPE_F32 || x->nb[0]!=sizeof(float) ||
        x->ne[0]!=z->ne[0] || x->ne[2]!=1 || x->ne[3]!=1 ||
        qwen_v16_overlap(z,x) || qwen_v16_overlap(z,y)) return false;
    // Each worker copies its eighth of each row. Keep the destination
    // snapshot separate from the history that is updated later in the graph.
    const size_t n = (size_t)z->ne[0]*sizeof(float)/8;
    char *out = (char *)z->data + n*p->ith;
    if (z->op == GGML_OP_GET_ROWS) {
        if (z->ne[1]<1 || z->ne[1]>3 || y->type!=GGML_TYPE_I32 ||
            !ggml_is_vector(y) || !ggml_is_contiguous(y) || y->ne[0]!=z->ne[1]) return false;
        QG_COUNT(2);
        for (int i=0; i<z->ne[1]; ++i) {
            int32_t idx;
            memcpy(&idx, (const char *)y->data + i*sizeof(idx), sizeof idx);
            GGML_ASSERT(idx >= 0 && idx < x->ne[1]);
            memcpy(out+i*z->nb[1], (const char *)x->data+idx*x->nb[1]+p->ith*n, n);
        }
    } else {
        if (z->op_params[0]!=1 || z->ne[0]!=8192 || x->ne[1]!=3 || y->type!=GGML_TYPE_F32 ||
            y->nb[0]!=sizeof(float) || y->ne[0]!=8192 || y->ne[1]<1 || y->ne[1]>4 ||
            y->ne[2]!=1 || y->ne[3]!=1 || y->ne[1]+3!=z->ne[1]) return false;
        QG_COUNT(3);
        for (int i=0; i<z->ne[1]; ++i) {
            const struct ggml_tensor *r = i<3 ? x : y;
            const size_t offset = (i<3 ? i : i-3)*r->nb[1];
            memcpy(out+i*z->nb[1], (const char *)r->data+offset+p->ith*n, n);
        }
    }
    return true;
}

static bool qg_dispatch(struct ggml_tensor *z, const struct ggml_compute_params *p) {
    if (p->nth!=8 || z->type!=GGML_TYPE_F32 || !ggml_is_contiguous(z) ||
        !qwen_v16_host(z) || !qwen_v16_host(z->src[0])) return false;
    switch (z->op) {
        case GGML_OP_DSV4_HC_PRE: return (qg_bits&1) && qg_pre(z,p);
        case GGML_OP_UNARY: return (qg_bits&1) && qg_activation(z,p);
        case GGML_OP_GET_ROWS: case GGML_OP_CONCAT: return (qg_bits&2) && qg_copy(z,p);
        default: return false;
    }
}
#undef QG_COUNT
