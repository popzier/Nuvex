// Compile the patched ggml-cpu.c with -DQWEN_TEST_FUSION for this test only.
#include "ggml-cpu.h"
#include "Depth.h"
#if defined(QWEN_WORKER_STOP)
#include "WorkerStop.h"
#include <thread>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Counts = std::array<int, 4>; // fused SSM, standalone SiLU, chains, leaves in chains
std::array<Counts, 8> paths{};
size_t compared = 0;
int cases = 0;
std::mt19937 rng(651871);
#if defined(QWEN_WORKER_STOP)
// Published before ggml_graph_compute starts its workers, cleared after
// they join. Worker 0 simulates an external caller during the fused node.
uint8_t *duringGroup;
#endif
struct Poll { int stop, calls; };
bool poll(void *data) {
    auto &p = *static_cast<Poll *>(data);
    return ++p.calls == p.stop;
}
} // namespace

// Each worker owns one row. Read only after ggml_graph_compute returns.
extern "C" void qwen_test_fusion(int worker, int path, int leaves) {
    if (worker < 0 || worker >= 8 || path < 0 || path > 2) std::abort();
    ++paths[worker][path];
    if (path == 2) paths[worker][3] += leaves;
#if defined(QWEN_WORKER_STOP)
    if (worker == 0 && path == 0 && duringGroup) {
        if (qwen_worker_stopped(duringGroup)) std::abort();
        std::thread(qwen_worker_stop, duringGroup).join();
    }
#endif
}

namespace {
struct Graph {
    using Bytes = std::vector<uint8_t>;
    static constexpr int guard = 64;
    static constexpr uint8_t marker = 0xa5;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{ggml_init({2u << 20, nullptr, true}), ggml_free};
    ggml_context *c = ctx.get();
    ggml_cgraph *g = ggml_new_graph(c);
    std::vector<Bytes> blocks;

    // Allocate each physical tensor separately. Views and deliberate aliases
    // inherit existing storage. Compare *all* blocks, including intermediates.
    ggml_tensor *alloc(ggml_tensor *z) {
        if (z->view_src || z->data) throw std::runtime_error("unexpected allocation");
        blocks.emplace_back(ggml_nbytes(z) + 2*guard, marker);
        z->data = blocks.back().data() + guard;
        return z;
    }
    ggml_tensor *input(int width, int rows, int tokens=1) {
        auto x = alloc(ggml_new_tensor_3d(c, GGML_TYPE_F32, width, rows, tokens));
        std::uniform_real_distribution<float> dist(-7.f, 7.f);
        std::generate_n(static_cast<float *>(x->data), ggml_nelements(x), [&] { return dist(rng); });
        return x;
    }
    void run(const char *name, ggml_tensor *last, Counts expected, int workers=8, int stop=-1) {
        ggml_build_forward_expand(g, last);
        const auto initial = blocks;
        auto execute = [&](bool ref, Counts want) {
            auto plan = ggml_graph_plan(g, workers, nullptr);
            if (plan.n_threads != workers) throw std::runtime_error("test did not activate all workers");
            Bytes work(plan.work_size + 2*guard, marker);
            plan.work_data = work.data() + guard;
            plan.use_ref = ref;
            Poll p{stop, 0};
#if defined(QWEN_WORKER_STOP)
            uint8_t flag = 0;
            if (stop < 0) {
                plan.abort_callback = qwen_worker_stopped;
                plan.abort_callback_data = &flag;
                if (stop == -2 || (ref && stop == -3)) qwen_worker_stop(&flag);
                if (!ref && stop == -3) duringGroup = &flag;
            }
#endif
            if (stop >= 0) {
                plan.abort_callback = poll;
                plan.abort_callback_data = &p;
            }
            paths = {};
            const auto status = ggml_graph_compute(g, &plan);
#if defined(QWEN_WORKER_STOP)
            duringGroup = nullptr;
#endif
            if (status != (stop > 0 || stop < -1 ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS))
                throw std::runtime_error("unexpected status");
            for (int i=0; i<8; ++i) {
                const auto &seen = paths[i];
                if (seen != want) {
                    std::fprintf(stderr, "%s worker %d ref %d saw %d/%d/%d/%d expected %d/%d/%d/%d\n",
                        name, i, ref, seen[0], seen[1], seen[2], seen[3], want[0], want[1], want[2], want[3]);
                    throw std::runtime_error("fusion coverage");
                }
            }
            auto guards = [](const Bytes &v) {
                for (int i=0; i<guard; ++i)
                    if (v[i] != marker || v[v.size()-1-i] != marker) throw std::runtime_error("buffer overrun");
            };
            guards(work);
            for (const auto &block : blocks) guards(block);
            return p.calls;
        };
        const int calls = execute(true, {});
#if defined(QWEN_WORKER_STOP)
        // The grouped path polls after convolution and SiLU, the reference
        // after convolution alone. The following addition must not start.
        if (stop < -1) {
            for (int pass=0;pass<2;++pass) {
                for (size_t i=0; i<blocks.size(); ++i)
                    std::copy(initial[i].begin(), initial[i].end(), blocks[i].begin());
                execute(false, expected);
                if (blocks.back() != initial.back()) throw std::runtime_error("work after cancellation");
            }
            ++cases;
            return;
        }
#endif
        const auto reference = blocks;
        for (int repeat=0; repeat<2; ++repeat) {
            for (size_t i=0; i<blocks.size(); ++i)
                std::copy(initial[i].begin(), initial[i].end(), blocks[i].begin());
            if (execute(false, expected) != calls) throw std::runtime_error("abort polling changed");
            for (size_t i=0; i<blocks.size(); ++i) {
                if (blocks[i] != reference[i]) {
                    const auto diff = std::mismatch(blocks[i].begin(), blocks[i].end(), reference[i].begin());
                    std::fprintf(stderr, "%s block %zu byte %td\n", name, i, diff.first-blocks[i].begin()-guard);
                    throw std::runtime_error("bit mismatch");
                }
                compared += blocks[i].size() - 2*guard;
            }
        }
        ++cases;
    }
};

enum class Storage { distinct, inplace, reuseInput, reuseKernel };
void convolution(int tokens, int workers, Storage storage, Counts want, int stop=-1, int width=8192, int k=4) {
    Graph f;
    auto c = f.c;
    auto x = f.input(tokens+k-1, width);
    auto w = f.input(k, width);
    auto z = f.alloc(ggml_ssm_conv(c, x, w));
    auto y = storage == Storage::inplace ? ggml_silu_inplace(c, z) : ggml_silu(c, z);
    // Model graph allocator recycling after the producer's last read.
    if (storage == Storage::reuseInput) y->data = static_cast<uint8_t *>(x->data) + 16;
    if (storage == Storage::reuseKernel) {
        if (ggml_nbytes(y) > ggml_nbytes(w)) throw std::runtime_error("kernel alias too small");
        y->data = w->data;
    }
    if (storage == Storage::distinct) {
        f.alloc(y);
        ggml_set_output(z); // the unfused intermediate must still be written
    }
    auto out = f.alloc(ggml_add(c, y, f.input(width, tokens))); // different worker partition
    f.run("convolution", out, want, workers, stop);
}

void padded_silu() {
    Graph f;
    auto x = f.input(8200, 4);
    auto view = ggml_view_2d(f.c, x, 8192, 4, x->nb[1], 16);
    f.run("strided SiLU", f.alloc(ggml_silu(f.c, view)), {});
}

void hc(int workers, int stop, bool inplace, Counts want) {
    Graph f;
    auto c = f.c;
    auto table = f.input(260, 4);
    auto view = ggml_view_2d(c, table, 4, 4, table->nb[1], 256*sizeof(float));
    auto a = f.alloc(ggml_sigmoid(c, view));
    auto b = inplace ? ggml_scale_inplace(c, a, 2.f) : f.alloc(ggml_scale(c, a, 2.f));
    // SCALE and SIGMOID alone request one thread. A wider consumer also
    // checks publication of the chain to workers 1..7.
    f.run("HC", f.alloc(ggml_add(c, f.input(2048, 4), b)), want, workers, stop);
}

void router(int tokens) {
    Graph f;
    auto c = f.c;
    auto values = f.input(1, 256, tokens);
    auto ids = f.alloc(ggml_new_tensor_2d(c, GGML_TYPE_I32, 8, tokens));
    for (int i=0; i<8*tokens; ++i) static_cast<int32_t *>(ids->data)[i] = (i*51+7)%256;
    auto selected = f.alloc(ggml_get_rows(c, values, ids));
    auto rows = ggml_reshape_2d(c, selected, 8, tokens);
    auto sums = f.alloc(ggml_sum_rows(c, rows));
    auto bounded = f.alloc(ggml_clamp(c, sums, 1e-6f, 1000.f));
    f.run("router", f.alloc(ggml_div(c, rows, bounded)), {0,0,1,4});
}

void gates(int tokens) {
    Graph f;
    auto c = f.c;
    auto sum = f.alloc(ggml_add(c, f.input(32, tokens), f.input(32, 1)));
    auto sp = f.alloc(ggml_softplus(c, sum));
    auto gate = f.alloc(ggml_mul(c, sp, f.input(32, 1)));
    ggml_build_forward_expand(f.g, gate);
    auto beta = f.alloc(ggml_sigmoid(c, f.input(1, 32, tokens)));
    f.run("gates", beta, tokens <= 4 ? Counts{0,0,1,4} : Counts{});
}

void ple() {
    Graph f;
    auto c = f.c;
    auto s = f.alloc(ggml_scale(c, f.input(1, 4, 4), 0.03125f));
    auto sign = f.alloc(ggml_sgn(c, s));
    auto a = f.alloc(ggml_abs(c, s));
    auto b = f.alloc(ggml_clamp(c, a, 1e-6f, std::numeric_limits<float>::infinity()));
    auto mag = f.alloc(ggml_sqrt(c, b));
    auto prod = f.alloc(ggml_mul(c, sign, mag));
    f.run("PLE", f.alloc(ggml_sigmoid(c, prod)), {0,0,1,7});
}
} // namespace

static void suite() {
    using S = Storage;
    for (int t=1; t<=4; ++t) {
        convolution(t, 8, S::distinct, {1,0,0,0});
        router(t);
        gates(t);
    }
    convolution(4, 8, S::inplace, {1,0,0,0});
    convolution(4, 8, S::reuseInput, {0,1,0,0});
    convolution(4, 8, S::reuseKernel, {0,1,0,0});
    convolution(4, 8, S::distinct, {0,1,0,0}, -1, 8192, 3);
    convolution(4, 8, S::distinct, {}, -1, 8191);
    convolution(5, 8, S::distinct, {});
    convolution(4, 8, S::distinct, {0,1,0,0}, 0);
    convolution(4, 8, S::distinct, {}, 1);
#if defined(QWEN_WORKER_STOP)
    convolution(4, 8, S::distinct, {1,0,0,0}, -2);
    convolution(4, 8, S::distinct, {1,0,0,0}, -3);
#endif
    padded_silu();
    for (int workers : {1, 4, 7}) {
        convolution(4, workers, S::distinct, {});
        hc(workers, -1, false, {});
    }
    hc(8, -1, false, {0,0,1,2});
    hc(8, -1, true, {0,0,1,2});
    hc(8, 0, false, {});
    hc(8, 1, false, {});
    ple();
    gates(5);
}

int main() {
    ggml_cpu_init();
    for (bool multi : {false, true}) {
        qwen_depth_test_graphs(multi);
        suite();
    }
    qwen_depth_test_graphs(false);
    std::printf("Fusion: %d graphs, %zu bytes bit-identical across two passes, depth off and on\n", cases, compared);
}
