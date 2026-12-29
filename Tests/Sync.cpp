// Exercise the scheduler with a shared pool. Each node consumes all outputs
// from its predecessor. There is no synchronization in the node itself.
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>
#include <stdexcept>

namespace {
constexpr int depth = 113;
struct Report {
    std::atomic<unsigned> missed{0};
    int workers = 0;
    int completed = 0;
    int cancel = 0;
};
struct Node {
    Report *report;
    int index;
};

void observe(ggml_tensor *dst, const ggml_tensor *a, int ith, int nth, void *data) {
    auto &node = *static_cast<Node *>(data);
    auto &run = *node.report;
    auto src = static_cast<const int32_t *>(a->data);
    auto out = static_cast<int32_t *>(dst->data);
    if (nth != run.workers) run.missed++;
    for (int i = 0; i < nth; ++i) {
        if (src[i] != 8 * node.index + i) run.missed++;
    }
    if ((node.index + 13 * ith) % 37 == 0) std::this_thread::yield();
    out[ith] = 8 * (node.index + 1) + ith;
}
bool poll(void *data) {
    auto &run = *static_cast<Report *>(data);
    return ++run.completed == run.cancel;
}
}

int main() {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({4u << 20, nullptr, false}), ggml_free);
    auto settings = ggml_threadpool_params_default(8);
    settings.poll = 1;
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> pool(
        ggml_threadpool_new(&settings), ggml_threadpool_free);
    if (!ctx || !pool) return 1;
    auto *graph = ggml_new_graph(ctx.get());
    auto *x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    for (int i = 0; i < 8; ++i) static_cast<int32_t *>(x->data)[i] = i;
    Report run;
    std::array<Node, depth> meta;
    std::array<ggml_tensor *, depth> states;
    for (int i = 0; i < depth; ++i) {
        meta[i] = {&run, i};
        x = ggml_map_custom1(ctx.get(), x, observe, GGML_N_TASKS_MAX, &meta[i]);
        states[i] = x;
    }
    ggml_build_forward_expand(graph, x);
    int graphs = 0, nodes = 0, canceled = 0, paired = 0, resumed = 0;
    bool eight = false, aborted = false;
    for (int iteration = 0; iteration < 32; ++iteration) {
        for (int workers : {8, 8, 8, 4, 8, 1, 8, 7, 8, 2, 8}) {
            for (auto *t : states) std::fill_n(static_cast<int32_t *>(t->data), 8, -1);
            run.workers = workers;
            run.completed = 0;
            run.cancel = graphs % 5 ? 0 : (graphs * 7) % (depth-1) + 1;
            auto plan = ggml_graph_plan(graph, workers, pool.get());
            std::vector<uint8_t> work(plan.work_size);
            plan.work_data = work.data();
            plan.abort_callback = poll;
            plan.abort_callback_data = &run;
            auto status = ggml_graph_compute(graph, &plan);
            if (status != (run.cancel ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS) ||
                run.completed != (run.cancel ? run.cancel : depth) || run.missed.load())
                throw std::runtime_error("incorrect graph completion or stale predecessor");
            if (eight && workers == 8) {
                ++paired;
                if (aborted) ++resumed;
            }
            eight = workers == 8;
            aborted = run.cancel != 0;
            const auto *last = static_cast<int32_t *>(states[run.completed-1]->data);
            for (int i = 0; i < workers; ++i)
                if (last[i] != 8*run.completed+i) throw std::runtime_error("missing final output");
            ++graphs;
            canceled += run.cancel != 0;
            nodes += run.completed;
        }
    }
    if (!paired || !resumed) throw std::runtime_error("no consecutive 8-worker graphs after abort");
    std::printf("Thread pool: %d graphs, %d cancellations, %d verified steps, %d consecutive 8-worker "
                "graphs (%d after cancellation).\n", graphs, canceled, nodes, paired, resumed);
}
