// Synthetic CPU graph for b13721's simulator-only GateUp.h. By default the
// eligible graph must actually fuse. Pass --unfused for a stock control build.
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

enum class Case { normal, consume_gate, different_ids };
constexpr int width = 2048, columns = 512, experts = 256, slots = 8;
static int graphs = 0, fused = 0, outputs = 0;

static void run(ggml_cgraph * graph, int threads, bool reference) {
    auto plan = ggml_graph_plan(graph, threads, nullptr);
    if (plan.n_threads != threads || !plan.work_size) throw std::runtime_error("unexpected CPU plan");
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    plan.use_ref = reference; // disables ggml_cpu_try_fuse_ops even in the patched build
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("CPU graph failed");
    }
    ++graphs;
}

static std::vector<float> snapshot(ggml_tensor * t) {
    const auto * p = static_cast<const float *>(t->data);
    if (t->type != GGML_TYPE_F32 || ggml_nelements(t) != slots * columns ||
            !std::all_of(p, p + slots * columns, [](float v) { return std::isfinite(v); })) {
        throw std::runtime_error("bad reference tensor");
    }
    return {p, p + slots * columns};
}

static void compare(ggml_tensor * actual, const std::vector<float> & expected, const char * name) {
    const auto * values = static_cast<const float *>(actual->data);
    for (int i = 0; i < slots * columns; ++i) {
        if (std::memcmp(values + i, &expected[i], sizeof(float))) {
            std::fprintf(stderr, "%s slot=%d column=%d expected=%a actual=%a\n",
                         name, i / columns, i % columns, expected[i], values[i]);
            throw std::runtime_error("output differs from unfused reference");
        }
        ++outputs;
    }
}

static void check(ggml_type type, bool expect_fusion) {
    // Reserve both full tensors but touch only selected slices. Use finite
    // FP16 scales, including the four packed nibbles of IQ1_M's scale.
    const size_t bytes = ggml_row_size(type, width) * columns * experts;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({2 * bytes + (1u << 20), nullptr, false}), ggml_free);
    if (!ctx) throw std::runtime_error("context allocation failed");
    auto * c = ctx.get();
    auto * wg = ggml_new_tensor_3d(c, type, width, columns, experts);
    auto * wu = ggml_new_tensor_3d(c, type, width, columns, experts);
    auto * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, 1, 1);
    auto * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, slots, 1);
    auto * other = ggml_new_tensor_2d(c, GGML_TYPE_I32, slots, 1);
    const int32_t selected[slots] = {255, 14, 0, -1, 9, 52, 14, 91};
    std::memcpy(ids->data, selected, sizeof(selected));
    std::reverse_copy(selected, selected + slots, static_cast<int32_t *>(other->data));

    std::mt19937 rng(3504);
    for (int i = 0; i < width; ++i) {
        static_cast<float *>(x->data)[i] = (int(rng() % 509) - 254) / 1024.f;
    }
    for (auto * weights : {wg, wu}) {
        for (int id : selected) {
            if (id < 0) continue;
            auto * slice = static_cast<uint8_t *>(weights->data) + id * weights->nb[2];
            for (size_t i = 0; i < weights->nb[2]; ++i) slice[i] = 0x30 | (rng() & 15);
        }
    }

    for (Case test : {Case::normal, Case::consume_gate, Case::different_ids}) {
        auto * gate = ggml_mul_mat_id(c, wg, x, ids);
        auto * up = ggml_mul_mat_id(c, wu, x, test == Case::different_ids ? other : ids);
        auto * z = ggml_swiglu_split(c, gate, up);
        auto * extra = test == Case::consume_gate ? ggml_add(c, z, gate) : nullptr;
        auto * graph = ggml_new_graph_custom(c, 16, false);
        ggml_build_forward_expand(graph, z);
        if (extra) ggml_build_forward_expand(graph, extra);
        if (ggml_graph_n_nodes(graph) != (extra ? 4 : 3) || ggml_graph_node(graph, 0) != gate ||
                ggml_graph_node(graph, 1) != up || ggml_graph_node(graph, 2) != z) {
            throw std::runtime_error("expected consecutive gate, up and SwiGLU nodes");
        }

        run(graph, 1, true);
        const auto gate_ref = snapshot(gate), up_ref = snapshot(up), z_ref = snapshot(z);
        const auto extra_ref = extra ? snapshot(extra) : std::vector<float>{};
        if (test == Case::normal) {
            if (std::memcmp(z_ref.data() + columns, z_ref.data() + 6 * columns, columns * sizeof(float)) ||
                    !std::all_of(z_ref.begin() + 3 * columns, z_ref.begin() + 4 * columns,
                                 [](float v) { return v == 0; })) {
                throw std::runtime_error("repeated or inactive expert mismatch");
            }
        }

        const std::vector<uint8_t> poison(ggml_nbytes(gate), 0xff);
        for (int threads : {1, 3, 8}) {
            try {
                for (auto * t : {gate, up, z, extra}) {
                    if (t) std::memset(t->data, 0xff, ggml_nbytes(t));
                }
                run(graph, threads, false);
                compare(z, z_ref, "SwiGLU");
                if (expect_fusion && test == Case::normal) {
                    // The fused kernel writes only z. Distinct, unaliased
                    // arena allocations make skipped projections observable.
                    if (std::memcmp(gate->data, poison.data(), poison.size()) ||
                            std::memcmp(up->data, poison.data(), poison.size())) {
                        throw std::runtime_error("eligible graph did not fuse");
                    }
                    ++fused;
                } else {
                    compare(gate, gate_ref, "gate");
                    compare(up, up_ref, "up");
                    if (extra) compare(extra, extra_ref, "gate consumer");
                }
            } catch (const std::exception &) {
                std::fprintf(stderr, "case=%d threads=%d\n", int(test), threads);
                throw;
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--unfused") != 0)) {
        std::fprintf(stderr, "Usage: %s [--unfused]\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();
    for (auto type : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS}) {
        try {
            check(type, argc == 1);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "%s: %s\n", ggml_type_name(type), e.what());
            return 1;
        }
    }
    std::printf("Gate/up passed: %d graph runs, %d fused, %d bit-identical FP32 outputs.\n",
                graphs, fused, outputs);
}
