// Synthetic b13721 Qwen4 Gated DeltaNet graph. The default requires real
// in-place dispatch. Pass --unfused for the unmodified CPU backend.
#include "ggml-cpu.h"
#ifdef QWEN_WIDE
#include "Depth.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr int dim = 128, heads = 32, q_heads = 16;
constexpr int row = dim*heads, state_size = dim*row;
constexpr size_t state_bytes = state_size*sizeof(float);
enum class Guard { none, side_view, side_result, export_view, export_result, separate, alias, no_scores };
int runs = 0, fused = 0, scratch = 0, fallback = 0;
size_t checked = 0;
using Values = std::vector<float>;

void run(ggml_cgraph * graph, int threads, bool reference) {
    auto plan = ggml_graph_plan(graph, threads, nullptr);
    if (plan.n_threads != threads || !plan.work_size) throw std::runtime_error("unexpected CPU plan");
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    plan.use_ref = reference;
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("CPU graph failed");
    }
    ++runs;
}

Values snapshot(const ggml_tensor * t) {
    const auto * p = static_cast<const float *>(t->data);
    if (!ggml_is_contiguous(t) || t->type != GGML_TYPE_F32 ||
        !std::all_of(p, p + ggml_nelements(t), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("bad reference tensor");
    }
    return {p, p + ggml_nelements(t)};
}

void compare(const ggml_tensor * actual, const Values & expected, const char * name) {
    if (ggml_nbytes(actual) != expected.size()*sizeof(float)) throw std::runtime_error("size mismatch");
    const auto * p = static_cast<const float *>(actual->data);
    if (std::memcmp(p, expected.data(), ggml_nbytes(actual))) {
        for (size_t i = 0; i < expected.size(); ++i) {
            if (std::memcmp(p+i, &expected[i], sizeof(float))) {
                std::fprintf(stderr, "%s[%zu] expected=%a actual=%a\n", name, i, expected[i], p[i]);
                break;
            }
        }
        throw std::runtime_error("output differs from unfused reference");
    }
    checked += expected.size();
}

void check(int nt, int pending, int replay, bool keep, Guard guard, bool patched) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({16u << 20, nullptr, false}), ggml_free);
    if (!ctx) throw std::runtime_error("context allocation failed");
    auto * c = ctx.get();
    std::mt19937 rng(3517 + nt);
    auto input = [&](int w, int h, int n) {
        auto * t = ggml_new_tensor_3d(c, GGML_TYPE_F32, w, h, n);
        auto * p = static_cast<float *>(t->data);
        for (int i = 0; i < w*h*n; ++i) p[i] = (int(rng() % 509) - 254) / 2048.f;
        return t;
    };
    auto gates = [&](int n, bool beta) {
        auto * t = input(1, heads, n);
        auto * p = static_cast<float *>(t->data);
        for (int i = 0; i < heads*n; ++i) p[i] += beta ? 0.5f : -0.25f;
        return t;
    };

    auto * cache = input(state_size, 1, 1);
    auto * state = ggml_reshape_3d(c, cache, dim, dim, heads);
    auto * q = guard == Guard::alias
        ? ggml_view_3d(c, cache, dim, q_heads, nt, dim*sizeof(float), dim*q_heads*sizeof(float), 0)
        : input(dim, q_heads, nt);
    auto * k = input(dim, q_heads, nt);
    // The normal Qwen4 V tensor occupies the second half of each conv row.
    auto * conv = input(2*row, 1, nt);
    auto * v = ggml_view_3d(c, conv, dim, heads, nt, dim*sizeof(float), conv->nb[2], row*sizeof(float));
    auto * gate = gates(nt, false);
    auto * beta = gates(nt, true);
    auto * pk = pending ? input(dim, q_heads, pending) : nullptr;
    auto * pv = pending ? input(dim, heads, pending) : nullptr;
    auto * pg = pending ? gates(2*pending, false) : nullptr;
    auto * nr = pending ? ggml_new_tensor_1d(c, GGML_TYPE_I32, 1) : nullptr;
    if (pending) {
        *static_cast<int32_t *>(nr->data) = replay;
        auto * p = static_cast<float *>(pg->data);
        for (int i = heads*pending; i < 2*heads*pending; ++i) p[i] += 0.75f;
    }
    auto make_gdn = [&](bool retain) {
        return ggml_gated_delta_net_ext(c, q, k, v, gate, beta, state, pk, pv, pg, nr, retain);
    };
    const auto initial = snapshot(cache);
    const size_t offset = nt*row*sizeof(float);
    // A second stock run without retention exposes the exact final temporary
    // state. The keep path must never commit this speculative suffix.
    Values evolved;
    if (keep) {
        auto * full = make_gdn(false);
        auto * final = ggml_view_1d(c, full, state_size, offset);
        auto * control = ggml_new_graph_custom(c, 32, false);
        ggml_build_forward_expand(control, final);
        run(control, 1, true);
        evolved = snapshot(final);
        compare(cache, initial, "control input");
    }

    auto * z = make_gdn(keep);
    auto * view = pending ? ggml_view_1d(c, z, state_size, offset)
        : ggml_view_3d(c, z, dim, dim, heads, dim*sizeof(float), dim*dim*sizeof(float), offset);
    auto * target = guard == Guard::separate ? input(state_size, 1, 1) : cache;
    auto * dest = ggml_view_1d(c, target, state_size, 0);
    auto * copy = ggml_cpy(c, view, dest);
    auto * graph = ggml_new_graph_custom(c, 64, false);
    if (guard == Guard::export_view) ggml_set_output(view);
    if (guard == Guard::export_result) ggml_set_output(z);
    ggml_build_forward_expand(graph, copy);
    const int i = ggml_graph_n_nodes(graph) - 4;
    if (i < 0 || ggml_graph_node(graph, i) != z || ggml_graph_node(graph, i+1) != view ||
        ggml_graph_node(graph, i+2) != dest || ggml_graph_node(graph, i+3) != copy) {
        throw std::runtime_error("expected consecutive GDN/VIEW/VIEW/CPY");
    }
    // In replay graphs writes to the pending buffer may separate the commit
    // from the attention score consumer. Use a distinct cache for this test.
    if (pending) {
        auto * next = ggml_new_tensor_3d(c, GGML_TYPE_F32, dim, q_heads, nt);
        ggml_build_forward_expand(graph, ggml_cpy(c, k, next));
    }
    auto * scores = ggml_view_3d(c, z, dim, heads, nt, dim*sizeof(float), row*sizeof(float), 0);
    if (guard != Guard::no_scores) ggml_build_forward_expand(graph, scores);
    ggml_tensor * side = nullptr;
    if (guard == Guard::side_view) side = ggml_dup(c, view);
    if (guard == Guard::side_result) side = ggml_dup(c, z);
    if (side) ggml_build_forward_expand(graph, side);

    auto reset = [&] {
        std::memcpy(cache->data, initial.data(), state_bytes);
        std::memset(z->data, 0xff, ggml_nbytes(z));
        if (target != cache) std::memset(target->data, 0xff, state_bytes);
        if (side) std::memset(side->data, 0xff, ggml_nbytes(side));
    };
    reset();
    run(graph, 1, true);
    const Values committed = snapshot(dest), expected_scores = snapshot(scores);
    const Values expected_side = side ? snapshot(side) : Values{};
    compare(view, committed, "reference CPY source");
    if (keep && replay == 0) compare(dest, initial, "keep without replay");
    if (keep && !std::memcmp(evolved.data(), committed.data(), state_bytes)) {
        throw std::runtime_error("keep case does not distinguish scratch from committed state");
    }

    const bool expect = patched && guard == Guard::none && nt <= 8 && pending <= 8;
    for (int threads : {1, 3, 8}) {
        try {
            reset();
            run(graph, threads, false);
            compare(scores, expected_scores, "attention");
            compare(dest, committed, "committed state");
            if (target != cache) compare(cache, initial, "separate input");
            if (side) compare(side, expected_side, "side consumer");
            if (!expect) {
                compare(view, committed, "fallback CPY source");
                ++fallback;
            } else if (keep
#if defined(QWEN_DELTA_NO_SCRATCH) && QWEN_DELTA_NO_SCRATCH
#ifdef QWEN_WIDE
                       && nt < 2
#else
                       && (nt < 2 || nt > 4)
#endif
#endif
            ) {
                compare(view, evolved, "speculative scratch");
                ++scratch;
                ++fused;
            } else {
                const auto * bytes = static_cast<const uint8_t *>(view->data);
                if (!std::all_of(bytes, bytes + state_bytes, [](uint8_t x) { return x == 0xff; })) {
                    throw std::runtime_error("expected in-place update, CPY source was written");
                }
                ++fused;
            }
        } catch (const std::exception &) {
            std::fprintf(stderr, "threads=%d\n", threads);
            throw;
        }
    }
}
} // namespace

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--unfused") != 0)) {
        std::fprintf(stderr, "Usage: %s [--unfused]\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();
#ifdef QWEN_WIDE
    qwen_depth_test_graphs(true);
#endif
    auto scenario = [&](int nt, int pending, int replay, bool keep, Guard guard = Guard::none) {
        try {
            check(nt, pending, replay, keep, guard, argc == 1);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "tokens=%d pending=%d replay=%d keep=%d guard=%d: %s\n",
                         nt, pending, replay, int(keep), int(guard), e.what());
            throw;
        }
    };
    try {
        for (int nt : {1, 2, 4, 8}) {
            scenario(nt, 0, 0, false);
            scenario(nt, 2, 1, false);
            scenario(nt, 2, 0, true);
            scenario(nt, 2, 1, true);
            scenario(nt, 2, 2, true);
        }
        // n_rs_seq=2/3 keeps three/four pending inputs. Test every
        // accepted prefix including zero and the entire prior verification.
        #ifdef QWEN_WIDE
        constexpr int max_pending = 8;
        #else
        constexpr int max_pending = 4;
        #endif
        for (int pending = 3; pending <= max_pending; ++pending) {
            for (int replay = 0; replay <= pending; ++replay) {
                scenario(pending, pending, replay, true);
                scenario(pending - 1, pending, replay, true);
            }
        }
        // A four-row verification can be followed by a shorter two-row one.
        for (int replay = 0; replay <= 4; ++replay) scenario(2, 4, replay, true);
        scenario(8, 8, 8, false);
        scenario(8, 8, 8, true);
        scenario(9, 0, 0, false);
        scenario(1, 9, 2, true);
        for (auto guard : {Guard::side_view, Guard::side_result, Guard::export_view, Guard::export_result,
                           Guard::separate, Guard::alias, Guard::no_scores}) {
            scenario(2, 0, 0, false, guard);
            scenario(2, 2, 1, true, guard);
            // Never discard the state when it is also consumed or exported.
            scenario(4, 4, 3, true, guard);
        }
    } catch (const std::exception &) {
        return 1;
    }
    std::printf("DeltaState passed: %d graph runs, %d fused (%d scratch), %d fallback, "
                "%zu bit-identical FP32 values.\n", runs, fused, scratch, fallback, checked);
}
