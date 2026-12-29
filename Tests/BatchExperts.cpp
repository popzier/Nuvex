// b13721 CPU graph test. Pass --unfused when linked with the stock library.
// The optimized build must actually use both batch paths, not just match output.
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr int width = 2048, hidden = 512, experts = 256, slots = 8;
enum class Case { normal, padded, disabled, distinct, consume_gate, other_ids, down_only };
int runs = 0, fused = 0, down_paths = 0, outputs = 0;

auto arena(size_t bytes) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({bytes, nullptr, false}), ggml_free);
    if (!ctx) throw std::runtime_error("context allocation failed");
    return ctx;
}

void run(ggml_cgraph * graph, int threads, bool reference, int down_rows = 0, bool batch = false) {
    auto plan = ggml_graph_plan(graph, threads, nullptr);
    if (plan.n_threads != threads || !plan.work_size) throw std::runtime_error("unexpected CPU plan");
    constexpr uint8_t poison = 0xa5;
    std::vector<uint8_t> work(plan.work_size, poison);
    plan.work_data = work.data();
    plan.use_ref = reference;
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("CPU graph failed");
    }
    ++runs;
    if (down_rows) {
        // For a standalone down node, b13721 puts a routing table immediately
        // after the quantized activations. BatchExperts only writes Q8_K data.
        const size_t offset = down_rows * ggml_row_size(GGML_TYPE_Q8_K, hidden);
        if (work.size() < offset + experts * sizeof(int64_t)) throw std::runtime_error("missing workspace");
        const auto * start = work.data() + offset;
        const bool untouched = std::all_of(start, start + experts * sizeof(int64_t),
                                           [](uint8_t v) { return v == poison; });
        if (untouched != batch) throw std::runtime_error("unexpected down dispatch");
        if (untouched) ++down_paths;
    }
}

std::vector<float> snapshot(const ggml_tensor * t) {
    const auto * p = static_cast<const float *>(t->data);
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
        !std::all_of(p, p + ggml_nelements(t), [](float v) { return std::isfinite(v); })) {
        throw std::runtime_error("bad reference tensor");
    }
    return {p, p + ggml_nelements(t)};
}

void compare(const ggml_tensor * t, const std::vector<float> & expected) {
    const auto * values = static_cast<const float *>(t->data);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::memcmp(values + i, &expected[i], sizeof(float))) {
            const size_t n = t->ne[0];
            std::fprintf(stderr, "%s token=%zu slot=%zu column=%zu expected=%a actual=%a\n",
                         t->name, i/n/slots, i/n%slots, i%n, expected[i], values[i]);
            throw std::runtime_error("output differs from reference");
        }
    }
    outputs += int(expected.size());
}

struct Weights {
    ggml_tensor * gate, * up, * down;
    bool ready[experts] = {};
    std::mt19937 rng{3504};

    void populate(int id) {
        if (id < 0 || ready[id]) return;
        // Touch only selected slices. Keep FP16 scales finite, including
        // the scale packed across four nibbles in IQ1_M.
        for (auto * w : {gate, up, down}) {
            auto * slice = static_cast<uint8_t *>(w->data) + id*w->nb[2];
            for (size_t i = 0; i < w->nb[2]; ++i) slice[i] = 0x30 | (rng() & 15);
        }
        ready[id] = true;
    }
};

void check(Weights & weights, int nt, Case test, bool patched) {
    const bool standalone = test == Case::down_only;
    const bool padded = standalone || test == Case::padded;
    auto context = arena(8u << 20);
    auto * c = context.get();
    // argsort top-k is a view with a full 256-expert row stride.
    auto * storage = ggml_new_tensor_2d(c, GGML_TYPE_I32, experts, nt);
    std::memset(storage->data, 0, ggml_nbytes(storage));
    auto * ids = ggml_view_2d(c, storage, slots, nt, storage->nb[1], 0);
    auto * other = ggml_new_tensor_2d(c, GGML_TYPE_I32, slots, nt);
    const int features = standalone ? hidden : width;
    const int rows = standalone ? slots : 1;
    const int stride = features + (padded ? 16 : 0);
    auto * input = ggml_new_tensor_2d(c, GGML_TYPE_F32, stride*rows + (padded ? 32 : 0), nt);
    auto * x = ggml_view_3d(c, input, features, rows, nt, stride*sizeof(float), input->nb[1], 0);
    for (int i = 0; i < ggml_nelements(input); ++i) {
        static_cast<float *>(input->data)[i] = (int(weights.rng() % 509) - 254) / 1024.f;
    }
    const int selected[slots] = {255, 14, 0, -1, 9, 52, 14, 91};
    for (int t = 0; t < nt; ++t) {
        for (int s = 0; s < slots; ++s) {
            int id = selected[(s + t) % slots];
            if (test == Case::disabled) id = -1;
            if (test == Case::distinct) id = slots*t + s;
            weights.populate(id);
            static_cast<int32_t *>(storage->data)[t*experts + s] = id;
            static_cast<int32_t *>(other->data)[t*slots + slots-1-s] = id;
        }
    }

    auto * graph = ggml_new_graph_custom(c, 32, false);
    std::vector<ggml_tensor *> expected;
    ggml_tensor * gate = nullptr, * up = nullptr, * z = x;
    if (!standalone) {
        gate = ggml_set_name(ggml_mul_mat_id(c, weights.gate, x, ids), "gate");
        up = ggml_set_name(ggml_mul_mat_id(c, weights.up, x, test == Case::other_ids ? other : ids), "up");
        z = ggml_set_name(ggml_swiglu_split(c, gate, up), "SwiGLU");
        expected = {gate, up, z};
        ggml_build_forward_expand(graph, z);
        const int i = ggml_graph_n_nodes(graph) - 3;
        if (i < 0 || ggml_graph_node(graph, i) != gate || ggml_graph_node(graph, i+1) != up ||
            ggml_graph_node(graph, i+2) != z) throw std::runtime_error("non-consecutive gate/up/SwiGLU");
    }
    auto * down = ggml_set_name(ggml_mul_mat_id(c, weights.down, z, ids), "down");
    expected.push_back(down);
    ggml_build_forward_expand(graph, down);
    if (test == Case::consume_gate) {
        auto * extra = ggml_set_name(ggml_add(c, z, gate), "gate consumer");
        expected.push_back(extra);
        ggml_build_forward_expand(graph, extra);
    }

    const int down_rows = standalone ? nt*slots : 0;
    run(graph, 1, true, down_rows);
    std::vector<std::vector<float>> refs;
    for (auto * t : expected) refs.push_back(snapshot(t));
    const bool batch = patched && nt <= 8;
    const bool fuse = batch && !standalone && test != Case::consume_gate && test != Case::other_ids;
    for (int threads : {1, 3, 8}) {
        try {
            for (auto * t : expected) std::memset(t->data, 0xff, ggml_nbytes(t));
            run(graph, threads, false, down_rows, batch);
            for (size_t i = 0; i < expected.size(); ++i) {
                auto * t = expected[i];
                if (fuse && (t == gate || t == up)) {
                    // Separate arena allocations let us see that temporary
                    // projections were skipped, even for all-disabled routes.
                    const auto * bytes = static_cast<const uint8_t *>(t->data);
                    if (!std::all_of(bytes, bytes + ggml_nbytes(t), [](uint8_t b) { return b == 0xff; })) {
                        throw std::runtime_error("eligible gate/up did not fuse");
                    }
                } else compare(t, refs[i]);
            }
            if (fuse) ++fused;
        } catch (const std::exception &) {
            std::fprintf(stderr, "threads=%d\n", threads);
            throw;
        }
    }
}

void suite(ggml_type gate, ggml_type down, bool patched) {
    const size_t bytes = 2*ggml_row_size(gate, width)*hidden + ggml_row_size(down, hidden)*width;
    auto ctx = arena(bytes*experts + (1u << 20));
    Weights weights{ggml_new_tensor_3d(ctx.get(), gate, width, hidden, experts),
                    ggml_new_tensor_3d(ctx.get(), gate, width, hidden, experts),
                    ggml_new_tensor_3d(ctx.get(), down, hidden, width, experts)};
    auto scenario = [&](int nt, Case test) {
        try {
            check(weights, nt, test, patched);
        } catch (const std::exception &) {
            std::fprintf(stderr, "%s/%s tokens=%d case=%d\n",
                         ggml_type_name(gate), ggml_type_name(down), nt, int(test));
            throw;
        }
    };
    for (int nt = 2; nt <= 8; ++nt) scenario(nt, Case::normal);
    scenario(2, Case::consume_gate);
    scenario(3, Case::other_ids);
    scenario(4, Case::padded);
    scenario(8, Case::disabled);
    scenario(9, Case::normal);
    for (int nt : {1, 2, 8, 9}) scenario(nt, Case::down_only);
    if (gate == GGML_TYPE_IQ1_S) scenario(8, Case::distinct);
}
} // namespace

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--unfused") != 0)) {
        std::fprintf(stderr, "Usage: %s [--unfused]\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();
    try {
        suite(GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, argc == 1);
        suite(GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS, argc == 1);
        suite(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, argc == 1);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Batch experts failed: %s\n", e.what());
        return 1;
    }
    std::printf("Batch experts passed: %d graph runs, %d fused, %d standalone batch down, "
                "%d bit-identical FP32 outputs.\n", runs, fused, down_paths, outputs);
}
