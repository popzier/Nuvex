// Compile with the simulator archive and the patched header in the test directory.
#include "MoeSum.h"
#include "SharedExpert.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

static ggml_tensor * input(ggml_context * c, int width, int t, bool padded) {
    if (!padded) return ggml_new_tensor_3d(c, GGML_TYPE_F32, width, 8, t);
    const int stride = width + 3, row = 8*stride + 5;
    ggml_tensor * storage = ggml_new_tensor_1d(c, GGML_TYPE_F32, t*row + 1);
    return ggml_view_3d(c, storage, width, 8, t, stride*sizeof(float), row*sizeof(float), sizeof(float));
}

static int check(int t, bool padded) {
    ggml_context * c = ggml_init({4 << 20, nullptr, false});
    auto * x = input(c, 2048, t, padded);
    auto * w = input(c, 1, t, padded);
    std::mt19937 seed(879+t);
    std::uniform_real_distribution<float> value(-16, 16), weight(0.01f, 0.25f);
    for (int r = 0; r < t; ++r) {
        for (int e = 0; e < 8; ++e) {
            auto * a = (float *)((char *)x->data + r*x->nb[2] + e*x->nb[1]);
            auto * b = (float *)((char *)w->data + r*w->nb[2] + e*w->nb[1]);
            for (int i = 0; i < 2048; ++i) a[i] = value(seed);
            *b = weight(seed);
            // Force cancellation, signed zero, and a product that would
            // leave a nonzero residue if contracted into the preceding add.
            a[0] = -0.0f;
            if (!r) {
                constexpr float ordered[] = {1e20f, 0, 1, -1e20f, 1, 0, 0, 0};
                *b = e == 1 ? 1.0f - 0x1p-23f : 1.0f;
                a[1] = ordered[e];
                a[2] = e == 0 ? -1.0f : e == 1 ? 1.0f + 0x1p-23f : 0.0f;
            }
        }
    }
    auto * product = ggml_mul(c, x, w);
    auto * old = ggml_custom_4d(c, GGML_TYPE_F32, 2048, t, 1, 1, &product, 1,
                                qwen_moe_sum::compute, GGML_N_TASKS_MAX, nullptr);
    auto * fused = qwen_moe_sum::weighted(c, x, w, t);
    assert(fused && fused->op == GGML_OP_CUSTOM && fused->src[0] == x && fused->src[1] == w);
    assert(fused->src[2] == nullptr && ggml_are_same_shape(fused, old));
    auto * ref = ggml_new_graph(c), * opt = ggml_new_graph(c);
    ggml_build_forward_expand(ref, old);
    ggml_build_forward_expand(opt, fused);
    assert(ggml_graph_n_nodes(ref) == ggml_graph_n_nodes(opt) + 1);
    for (int i = 0; i < ggml_graph_n_nodes(opt); ++i)
        assert(ggml_graph_node(opt, i)->op != GGML_OP_MUL);
    assert(ggml_graph_compute_with_ctx(c, ref, 1) == GGML_STATUS_SUCCESS);
    const auto * a = static_cast<const float *>(old->data);
    const auto * b = static_cast<const float *>(fused->data);
    assert(std::signbit(a[0]) && a[1] == 1 && a[2] == 0);
    for (int nth : {1,3,8}) {
        memset(fused->data, 0xff, ggml_nbytes(fused));
        assert(ggml_graph_compute_with_ctx(c, opt, nth) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < t*2048; ++i) {
            if (memcmp(a+i,b+i,sizeof(float))) {
                fprintf(stderr, "Mismatch tokens=%d padded=%d nth=%d offset=%d expected=%a got=%a\n",
                        t, padded, nth, i, a[i], b[i]);
                std::abort();
            }
        }
    }
    // Shape and stride fallbacks must not construct an invalid graph.
    for (int i = 0; i < 9; ++i) {
        ggml_tensor u = *x, v = *w;
        switch (i) {
            case 0: v.type = GGML_TYPE_F16; break;
            case 1: u.ne[0] -= 1; break;
            case 2: v.ne[0] = 2; break;
            case 3: v.ne[1] = 7; break;
            case 4: v.ne[2] += 1; break;
            case 5: ++v.nb[1]; break;
            case 6: u.nb[1] = 4; break;
            case 7: v.ne[3] = 2; break;
            case 8: u.ne[2] = v.ne[2] = 9; break;
        }
        assert(!qwen_moe_sum::weighted(c, &u, &v, i == 8 ? 9 : t));
    }
    ggml_free(c);
    return 3*t*2048;
}

static int shared_test(int rows) {
    ggml_context *c=ggml_init({4 << 20,nullptr,false});
    auto *route=ggml_new_tensor_2d(c,GGML_TYPE_F32,2048,rows);
    auto *shared=ggml_new_tensor_2d(c,GGML_TYPE_F32,2048,rows);
    auto *scale=ggml_new_tensor_2d(c,GGML_TYPE_F32,1,rows);
    std::mt19937 gen(292+rows);
    for(auto *z : {route, shared, scale}) {
        auto *a=static_cast<float *>(z->data);
        for(int i=0;i<ggml_nelements(z);++i) a[i]=(int(gen()%65535)-32767)/8192.0f;
    }
    static_cast<float *>(route->data)[0]=-1.f;
    static_cast<float *>(shared->data)[0]=1.f+0x1p-23f;
    static_cast<float *>(scale->data)[0]=1.f-0x1p-23f;
    auto *old=ggml_add(c,route,ggml_mul(c,shared,scale));
    auto *joined=qwen_shared_expert::build(c,route,shared,scale);
    if(rows>8) {
        assert(!joined);
        ggml_free(c);
        return 0;
    }
    assert(joined);
    ggml_tensor v=*scale;
    v.nb[1]+=8;
    if(rows>1) assert(!qwen_shared_expert::build(c,route,shared,&v));
    auto *ref=ggml_new_graph(c), *test=ggml_new_graph(c);
    ggml_build_forward_expand(ref,old);
    ggml_build_forward_expand(test,joined);
    assert(ggml_graph_n_nodes(test)==1 && ggml_graph_n_nodes(ref)==2);
    assert(ggml_graph_compute_with_ctx(c,ref,1)==GGML_STATUS_SUCCESS);
    assert(static_cast<float *>(old->data)[0]==0);
    for(int n : {1,3,8}) {
        memset(joined->data,0xff,ggml_nbytes(joined));
        assert(ggml_graph_compute_with_ctx(c,test,n)==GGML_STATUS_SUCCESS);
        assert(!memcmp(old->data,joined->data,ggml_nbytes(old)));
    }
    ggml_free(c);
    return 3*rows*2048;
}

int main() {
    int values=0;
    for(int rows=1;rows<=9;++rows) values+=shared_test(rows);
    printf("%d shared expert outputs matched b13721 MUL + ADD bitwise\n",values);
    ggml_cpu_init();
    int count = 0;
    for (bool padded : {false, true})
        for (int t = 1; t <= 8; ++t) count += check(t, padded);
    printf("%d weighted MoE outputs matched b13721 MUL + CUSTOM bitwise, 1/3/8 threads, 1..8 tokens, compact and padded\n", count);
}
