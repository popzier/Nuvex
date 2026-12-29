// Standalone graph comparison. Link a CPU object built with the test callback.
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

extern "C" void qwen_gate_switch(int mode);
namespace {
using Bytes = std::vector<uint8_t>;
using Tensor = ggml_tensor *;
constexpr size_t guard = 128;
constexpr uint8_t marker = 0xa5;
std::array<std::array<int,4>,8> hits{};
std::array<int,4> covered{};
int cases, checks;
size_t compared;
std::mt19937 rng(471923);
}

// One writer per worker. Reset and read only with the graph stopped.
extern "C" void qwen_gate_test(int worker, int kind) {
    if (worker < 0 || worker >= 8 || kind < 0 || kind >= 4) std::abort();
    ++hits[worker][kind];
}

namespace {
void guards(const Bytes &b) {
    for (size_t i=0;i<guard;++i)
        if (b[i]!=marker || b[b.size()-1-i]!=marker) throw std::runtime_error("guard overwritten");
}

struct Graph {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> owner{ggml_init({2u<<20,nullptr,true}),ggml_free};
    ggml_context *c = owner.get();
    ggml_cgraph *g = ggml_new_graph(c);
    std::vector<Bytes> blocks;

    Tensor alloc(Tensor t) {
        if (t->data || t->view_src) throw std::runtime_error("storage already bound");
        blocks.emplace_back(ggml_nbytes(t)+2*guard,marker);
        t->data = blocks.back().data()+guard;
        return t;
    }
    // Outer strides can contain both row padding and a separate plane gap.
    static Tensor pad(Tensor t, int extra) {
        t->nb[1] += sizeof(float)*extra;
        t->nb[2] = t->nb[1]*t->ne[1] + (extra ? 5*sizeof(float) : 0);
        t->nb[3] = t->nb[2]*t->ne[2];
        return t;
    }
    Tensor input(int n, int rows, int tokens=1, int extra=0) {
        auto t=alloc(pad(ggml_new_tensor_3d(c,GGML_TYPE_F32,n,rows,tokens),extra));
        std::uniform_real_distribution<float> dist(-12.f,12.f);
        auto p=static_cast<float *>(t->data);
        std::generate_n(p,ggml_nbytes(t)/sizeof(float),[&] { return dist(rng); });
        // Near zero and expf's saturation/overflow transitions, still finite.
        const float special[]={0.f,-0.f,1.e-7f,-1.e-7f,16.64f,-16.64f,88.72f,-88.72f,89.f,-89.f,110.f,-110.f};
        std::copy_n(special,std::min<size_t>(n,sizeof(special)/sizeof(*special)),p);
        return t;
    }

    // Set only actual output elements to stale bytes. Padding must stay intact.
    static void poison(Tensor t, uint8_t value) {
        for (int64_t j=0;j<t->ne[2];++j) for (int64_t i=0;i<t->ne[1];++i)
            std::memset(static_cast<uint8_t *>(t->data)+j*t->nb[2]+i*t->nb[1],value,t->ne[0]*sizeof(float));
    }
    void check(const char *name, int kind, Tensor y, bool eligible, int workers=8) {
        const bool shared = y->data != nullptr;
        if (!shared) alloc(y);
        ggml_build_forward_expand(g,y);
        // Standalone small GET_ROWS and SIGMOID can plan one thread. Add a
        // consumer that requests the full team and observes all output writes.
        auto a = ggml_is_contiguous(y) ? y : alloc(ggml_cont(c,y));
        auto bias = input(int(y->ne[0]),int(y->ne[1]),int(y->ne[2]));
        auto last = alloc(ggml_add(c,a,bias));
        ggml_build_forward_expand(g,last);
        const auto initial=blocks;
        std::vector<Bytes> expected;
        for (int mode : {0,3,1,2}) {
            for (size_t i=0;i<blocks.size();++i)
                std::copy(initial[i].begin(),initial[i].end(),blocks[i].begin());
            if (!shared) poison(y,uint8_t(0x31+mode));
            if (a!=y) poison(a,uint8_t(0x51+mode));
            poison(last,uint8_t(0x61+mode));
            qwen_gate_switch(mode);
            auto plan=ggml_graph_plan(g,workers,nullptr);
            if (plan.n_threads!=workers) throw std::runtime_error("wrong thread count");
            Bytes work(plan.work_size+2*guard,marker);
            plan.work_data=work.data()+guard;
            plan.use_ref=false; // mode zero alone selects the unmodified kernels
            hits={};
            if (ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("compute failed");
            bool active=eligible && workers==8 && (mode & (kind<2 ? 1 : 2));
            for (int i=0;i<8;++i) for (int j=0;j<4;++j) {
                const int want=int(active && j==kind);
                if (hits[i][j]!=want) {
                    std::fprintf(stderr,"%s kind=%d mode=%d worker=%d hook=%d got=%d expected=%d\n",
                                 name,kind,mode,i,j,hits[i][j],want);
                    throw std::runtime_error("unexpected Gate path");
                }
            }
            guards(work);
            for (auto &b:blocks) guards(b);
            if (!mode) { expected=blocks; continue; }
            for (size_t i=0;i<blocks.size();++i) {
                if (blocks[i]!=expected[i]) {
                    const auto delta=std::mismatch(blocks[i].begin(),blocks[i].end(),expected[i].begin());
                    const auto off=static_cast<size_t>(delta.first-blocks[i].begin());
                    uint32_t got,ref;
                    std::memcpy(&got,blocks[i].data()+(off & ~size_t(3)),4);
                    std::memcpy(&ref,expected[i].data()+(off & ~size_t(3)),4);
                    std::fprintf(stderr,"%s mode=%d workers=%d kind=%d block=%zu word=%zu got=%08x expected=%08x\n",
                                 name,mode,workers,kind,i,(off-guard)/4,got,ref);
                    throw std::runtime_error("mismatched bytes");
                }
            }
            if (active && mode==3) ++covered[kind];
            compared+=ggml_nelements(y);
            ++checks;
        }
        ++cases;
    }
};

enum Case { plain, padA, padB, padBoth, inPlace, overlap, padOut, sizeOff, axisOff, ungated, otherUnary };
void hc(int t, Case m=plain, int workers=8, float scale=.25f) {
    Graph g;
    int n=m==sizeOff ? 2032 : 2048, heads=m==axisOff ? 3 : 4;
    auto x=g.input(n,heads,t,m==padA?7:0);
    auto w=m==ungated ? g.input(heads,t) : g.input(n,heads,t,m==padB?5:0);
    auto y=m==ungated ? ggml_dsv4_hc_pre(g.c,x,w) : ggml_dsv4_hc_pre_gated(g.c,x,w,scale);
    if (m==padOut) Graph::pad(y,13);
    if (m==overlap) {
        // One token only. Every output lane reads and replaces its own x lane.
        if (t!=1) std::abort();
        y->data=x->data;
    }
    g.check("hc",0,y,m==plain && t<=4,workers);
}
void sigmoid(int t,int n,Case m=plain,int workers=8) {
    Graph g;
    int rows=m==axisOff ? 17 : 4096/n;
    auto x=g.input(n,rows,t,m==padA || m==padBoth?7:0);
    auto y=m==otherUnary ? ggml_tanh(g.c,x) :
           m==inPlace || m==padBoth ? ggml_sigmoid_inplace(g.c,x) : ggml_sigmoid(g.c,x);
    if (m==padOut) Graph::pad(y,9);
    g.check("sigmoid",1,y,(m==plain || m==inPlace || m==padA) && t<=4 && (n==128 || n==256),workers);
}
void gather(int t,int n,Case m=plain,int workers=8) {
    Graph g;
    auto x=g.input(n,7,1,m==padA?13:0);
    auto ids=g.alloc(ggml_new_tensor_1d(g.c,GGML_TYPE_I32,t));
    const int32_t order[]={6,6,0,2};
    std::memcpy(ids->data,order,size_t(t)*sizeof(int32_t));
    auto y=ggml_get_rows(g.c,x,ids);
    if (m==padOut) Graph::pad(y,17);
    if (m==overlap) {
        // The output lies inside source storage, outside all gathered rows.
        y->data=static_cast<float *>(x->data)+n;
    }
    g.check("get_rows",2,y,(m==plain || m==padA) && t<=3 && (n==8192 || n==16384),workers);
}
void concat(int t,Case m=plain,int workers=8) {
    Graph g;
    int n=m==sizeOff ? 4096 : 8192;
    int rows=m==axisOff ? 2 : 3;
    auto x=g.input(n,rows,1,m==overlap ? n*(rows+t+1) : m==padA || m==padBoth ? 11 : 0);
    auto b=g.input(n,t,1,m==padB || m==padBoth ? 19 : 0);
    auto y=ggml_concat(g.c,x,b,1);
    if (m==padOut) Graph::pad(y,7);
    // Contiguous output entirely inside the first row's padding. The source
    // span overlaps, but no actual memcpy reads from memory being written.
    if (m==overlap) y->data=static_cast<float *>(x->data)+n;
    g.check("concat",3,y,(m==plain || m==padA || m==padB || m==padBoth) && t<=4,workers);
}
} // namespace

int main() {
    try {
        for (int t=1;t<=4;++t) {
            hc(t);
            for (int n : {128,256}) for (auto m : {plain,padA,inPlace}) sigmoid(t,n,m);
            if (t<=3) for (int n : {8192,16384}) for (auto m : {plain,padA}) gather(t,n,m);
            for (auto m : {plain,padA,padB,padBoth}) concat(t,m);
        }
        hc(3,plain,8,-.375f);
        for (auto m : {padA,padB,padOut,sizeOff,axisOff,ungated}) hc(3,m);
        hc(1,overlap); hc(5);
        for (auto m : {padBoth,padOut,axisOff,otherUnary}) sigmoid(3,128,m);
        sigmoid(5,256); sigmoid(3,64);
        gather(4,8192); gather(3,4096);
        for (auto m : {overlap,padOut}) gather(3,16384,m);
        for (auto m : {sizeOff,axisOff,padOut,overlap}) concat(3,m);
        concat(5);
        for (int workers : {1,3,7}) {
            hc(3,plain,workers); sigmoid(2,256,plain,workers);
            gather(3,8192,plain,workers); concat(2,plain,workers);
        }
        qwen_gate_switch(0);
        std::printf("GateOps passed %d cases, %d comparisons, %zu output values bitwise; mode 3 fast graphs %d/%d/%d/%d\n",
                    cases,checks,compared,covered[0],covered[1],covered[2],covered[3]);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"GateOps error at case %d: %s\n",cases+1,e.what());
        return 1;
    }
}
