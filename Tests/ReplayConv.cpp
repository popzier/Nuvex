// Compile the generated ggml-cpu.c with -DQWEN_TEST_REPLAY_CONV.
// Add -DQWEN_WORKER_STOP here for the app's poll.patch and WorkerStop.c.
#include "ggml-cpu.h"
#include "Depth.h"
#ifdef QWEN_WORKER_STOP
#include "WorkerStop.h"
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

static std::array<int,8> fused;
#ifdef QWEN_WORKER_STOP
static uint8_t *interrupt;
#endif
extern "C" void qwen_test_replay_conv(int ith) {
    ++fused.at(ith);
#ifdef QWEN_WORKER_STOP
    if (ith == 0 && interrupt) qwen_worker_stop(interrupt);
#endif
}

static bool poll(void *data) {
    ++*static_cast<int *>(data);
    return false;
}
enum Mode { normal, inplace, pad, reuse, shifted, aliasKernel, keep, side, custom, cancel };
static constexpr int width = 8192, guard = 32;
using Block = std::vector<float>;
static int cases;
static size_t compared;
void check(int rows, Mode mode, int workers, bool expect) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({2u<<20,nullptr,true}),ggml_free);
    auto c = ctx.get();
    auto g = ggml_new_graph(c);
    std::vector<Block> blocks;
    std::mt19937 rng(71001+rows);
    auto alloc = [&](ggml_tensor *t, bool source=false) {
        blocks.emplace_back(ggml_nelements(t)+guard*2, -7777.0f);
        auto *p = blocks.back().data()+guard;
        t->data = p;
        if (source) {
            std::uniform_real_distribution<float> dist(-3.f,3.f);
            std::generate_n(p,ggml_nelements(t),[&] { return dist(rng); });
            std::fill_n(p,8,0.f);
        }
        return t;
    };
    auto *src = alloc(ggml_new_tensor_2d(c,GGML_TYPE_F32,width+(mode==pad?16:0),rows+3),true);
    auto *x = mode == pad ? ggml_view_2d(c,src,width,rows+3,src->nb[1],16) : src;
    auto *w = alloc(ggml_new_tensor_2d(c,GGML_TYPE_F32,4,width),true);
    const size_t cont = blocks.size();
    auto *u = alloc(ggml_cont(c,ggml_transpose(c,x)));
    auto *z = ggml_ssm_conv(c,u,w);
    if (mode == reuse || mode == shifted) z->data = static_cast<float *>(src->data)+(mode==reuse?width:4);
    else alloc(z);
    auto *y = mode == inplace ? ggml_silu_inplace(c,z) : ggml_silu(c,z);
    if (mode == aliasKernel) y->data = w->data;
    else if (mode != inplace) alloc(y);
    if (mode == keep) ggml_set_output(u);
    auto *last = alloc(ggml_add(c,y,alloc(ggml_new_tensor_2d(c,GGML_TYPE_F32,width,rows),true)));
    ggml_build_forward_expand(g,last);
    if (mode == side) ggml_build_forward_expand(g,alloc(ggml_scale(c,u,0.125f)));

    auto run = [&](bool ref) {
        auto plan = ggml_graph_plan(g,workers,nullptr);
        if (plan.n_threads!=workers) throw std::runtime_error("worker count");
        std::vector<uint8_t> work(plan.work_size+256,0xa5);
        plan.work_data = work.data()+128;
        plan.use_ref = ref;
        int calls = 0;
#ifdef QWEN_WORKER_STOP
        uint8_t flag=0;
        plan.abort_callback = qwen_worker_stopped;
        plan.abort_callback_data = &flag;
        if (mode == cancel && !ref) interrupt = &flag;
#endif
        if (mode == custom) {
            plan.abort_callback = poll;
            plan.abort_callback_data = &calls;
        }
        fused = {};
        auto status = ggml_graph_compute(g,&plan);
#ifdef QWEN_WORKER_STOP
        interrupt = nullptr;
#endif
        if (status != ((mode==cancel && !ref) ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS))
            throw std::runtime_error("unexpected completion");
        for (int i=0;i<8;++i) {
            if (fused[i] != int(!ref && expect && i<workers)) throw std::runtime_error("wrong fusion path");
        }
        for (const auto &b : blocks) for (int i=0;i<guard;++i)
            if (b[i] != -7777.f || b[b.size()-1-i] != -7777.f) throw std::runtime_error("overrun");
        return calls;
    };
    const auto start=blocks;
    const int polls=run(true);
    auto expected=blocks;
    if (expect) expected[cont]=start[cont]; // omitted CONT must not write
    if (mode==cancel) expected.back()=start.back(); // the following ADD must not start
    for (size_t i=0;i<blocks.size();++i) std::copy(start[i].begin(),start[i].end(),blocks[i].begin());
    if (run(false)!=polls) throw std::runtime_error("changed callback count");
    for (size_t i=0;i<blocks.size();++i) {
        if (std::memcmp(blocks[i].data(),expected[i].data(),blocks[i].size()*sizeof(float))) {
            std::fprintf(stderr,"mismatch rows=%d mode=%d workers=%d storage=%zu\n", rows,int(mode),workers,i);
            throw std::runtime_error("float bits differ");
        }
        compared+=blocks[i].size()-guard*2;
    }
    ++cases;
}

int main() {
    try {
        for (int t=1;t<=4;++t) {
            check(t,normal,8,true);
            check(t,inplace,8,true);
            check(t,pad,8,true);
            check(t,reuse,8,true);
        }
        for (auto m : {shifted,aliasKernel,keep,side,custom}) check(4,m,8,false);
        check(2,normal,3,false);
        check(5,normal,8,false);
#ifdef QWEN_WORKER_STOP
        check(3,cancel,8,true);
#endif
        std::printf("ReplayConv passed %d cases, %zu floats compared bitwise\n",cases,compared);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"ReplayConv error at case %d: %s\n",cases+1,e.what());
        return 1;
    }
}
