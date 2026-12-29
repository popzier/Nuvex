// Exercise successive graph sizes on a single pool with a mix of reference
// and optimized nodes. Re-read all intermediate results, including after
// cancellation, to check that a fast worker did not escape a graph boundary.
#include "ggml-cpu.h"
#include "Depth.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void require(bool pass, const char *why) {
    if (!pass) {
        std::fprintf(stderr, "Pool transition: %s\n", why);
        std::abort();
    }
}
struct Stop { int end, seen; };
static bool stop(void *data) {
    auto &p = *static_cast<Stop *>(data);
    return ++p.seen == p.end;
}

int main() {
    ggml_cpu_init();
    auto config = ggml_threadpool_params_default(8);
    config.poll = 1;
    auto *pool = ggml_threadpool_new(&config);
    auto *ctx = ggml_init({4u<<20, nullptr, false});
    require(pool && ctx, "setup");
    constexpr int width = 128, rows = 32, size = width*rows, steps = 11;
    auto *graph = ggml_new_graph(ctx);
    auto *base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto *increment = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    std::array<ggml_tensor *,steps> output;
    for (int j=0; j<steps; ++j) output[j] = ggml_add(ctx, j ? output[j-1] : base, increment);
    ggml_build_forward_expand(graph, output.back());
    const int count[] = {8,1,8,7,8,4,8,8};
    int stops = 0;
    for (int i=0; i<128; ++i) {
        if (i%17 == 3) {
            ggml_threadpool_pause(pool);
            ggml_threadpool_resume(pool);
        }
        const int workers = count[i%8];
        qwen_depth_enable(pool, i%5 != 1);
        auto plan = ggml_graph_plan(graph, workers, pool);
        require(plan.n_threads == workers, "active team size");
        std::vector<uint8_t> scratch(plan.work_size);
        plan.work_data = scratch.data();
        plan.use_ref = i%9 == 5;
        Stop test = {i%7 == 0 ? 1 + (i%10) : -1, 0};
        plan.abort_callback = stop;
        plan.abort_callback_data = &test;
        for (int j=0; j<size; ++j) {
            static_cast<float *>(base->data)[j] = j+i;
            static_cast<float *>(increment->data)[j] = j%7 + 1;
        }
        for (auto *x : output) std::fill_n(static_cast<float *>(x->data), size, -1.f);
        const auto result = ggml_graph_compute(graph, &plan);
        if (test.end > 0) ++stops;
        require(result == (test.end > 0 ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS), "completion");
        require(test.seen == (test.end > 0 ? test.end : steps), "cancel polling");
        for (int k=0; k<steps; ++k) for (int j=0; j<size; ++j) {
            const float expected = k < test.seen ? j+i+(k+1)*(1+j%7) : -1;
            require(static_cast<float *>(output[k]->data)[j] == expected, "incorrect data across graphs");
        }
    }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
    std::printf("Pool: 128 transitions across 1/4/7/8 workers, %d cancellations, all values matched\n", stops);
}
