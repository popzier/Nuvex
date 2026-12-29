// Compare the simulator fast paths to b13721's reference CPU execution.
#include "ggml-cpu.h"
#ifdef QWEN_DEPTH
#include "Depth.h"
#endif
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef QWEN_DEPTH_CORE
static int expanded[9][2];
extern "C" void qwen_test_bf_expand(int width, int available) {
    ++expanded[width][available];
}
#endif
namespace {
std::mt19937 rng(8097);
size_t compared = 0;
int partial = 0;
void run(ggml_cgraph *graph, int threads, bool ref, size_t minimum=0) {
    auto plan = ggml_graph_plan(graph, threads, nullptr);
    plan.work_size = std::max(plan.work_size, minimum);
    std::vector<uint8_t> work(plan.work_size + 64, 0x5a);
    plan.work_data = work.data();
    plan.use_ref = ref;
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) throw std::runtime_error("graph failed");
    if (!std::all_of(work.end()-64, work.end(), [](uint8_t b) { return b == 0x5a; }))
        throw std::runtime_error("graph work buffer overrun");
}

void check(ggml_context *ctx, ggml_tensor *z, int threads) {
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, z);
    run(graph, threads, true);
    std::vector<uint8_t> expected(ggml_nbytes(z));
    memcpy(expected.data(), z->data, expected.size());
    memset(z->data, 0xff, expected.size());
    run(graph, threads, false);
    if (memcmp(z->data, expected.data(), expected.size())) {
        fprintf(stderr, "%s: %lld x %lld x %lld, %d threads\n", ggml_op_name(z->op), (long long)z->ne[0],
                (long long)z->ne[1], (long long)z->ne[2], threads);
        throw std::runtime_error("bit mismatch");
    }
    compared += expected.size() / sizeof(float);
}

ggml_tensor *input(ggml_context *ctx, int width, int rows, int tokens = 1) {
    auto t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, rows, tokens);
    std::uniform_real_distribution<float> dist(-12.0f, 12.0f);
    auto p = static_cast<float *>(t->data);
    std::generate_n(p, ggml_nelements(t), [&]() { return dist(rng); });
    return t;
}

void projection(ggml_type type, int rows, int workers, int tokens=2, int probe=0) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({48u << 20, nullptr, false}), ggml_free);
    auto c = ctx.get();
    auto w = ggml_new_tensor_2d(c, type, 2048, rows);
    auto x = input(c, 2048, tokens);
    std::uniform_real_distribution<float> dist(-4, 4);
    std::vector<float> row(2048);
    for (int i=0; i<rows; ++i) {
        for (auto &f : row) f = i % 13 ? dist(rng) : 0.f;
        if (type == GGML_TYPE_BF16)
            ggml_fp32_to_bf16_row(row.data(), static_cast<ggml_bf16_t *>(w->data) + 2048*i, 2048);
        else
            std::copy(row.begin(), row.end(), static_cast<float *>(w->data) + 2048*i);
    }
    // Supply enough space to reuse the activation expansion in the same
    // manner as an entire target graph. One weight row forces local retry.
    if (probe) {
        static_cast<ggml_bf16_t *>(w->data)[2048+9].bits = 0x6000;
        if (probe == 2) static_cast<float *>(x->data)[tokens*2048-3] = 0x1p-64f;
    }
    auto z = ggml_mul_mat(c, w, x);
    if (tokens < 3 && !probe) {
        check(c, z, workers);
        return;
    }

    // Compare every output to independent single-token GEMVs.
    std::vector<float> expected(tokens * rows);
    for (int t = 0; t < tokens; ++t) {
        auto view = ggml_view_2d(c, x, 2048, 1, x->nb[1], t*x->nb[1]);
        auto single = ggml_mul_mat(c, w, view);
        auto graph = ggml_new_graph(c);
        ggml_build_forward_expand(graph, single);
        run(graph, 1, true);
        memcpy(expected.data() + t*rows, single->data, rows*sizeof(float));
    }

    auto graph = ggml_new_graph(c);
    ggml_build_forward_expand(graph, z);
    memset(z->data, 0xff, ggml_nbytes(z));
    run(graph, workers, false, probe ? 2048*tokens*10 + 8*sizeof(int) : 0);
    auto actual = static_cast<const float *>(z->data);
    for (int i = 0; i < rows*tokens; ++i) {
        if (memcmp(actual + i, expected.data() + i, sizeof(float))) {
            fprintf(stderr, "%s, %d outputs, %d tokens, token %d output %d, expected %a got %a\n",
                    ggml_type_name(type), rows, tokens, i/rows, i%rows, expected[i], actual[i]);
            throw std::runtime_error("multi-row projection differs from single-token GEMV");
        }
    }
    compared += expected.size();
}

void floating(int tokens, int threads, int width, int streams) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({32u << 20, nullptr, false}), ggml_free);
    auto c = ctx.get();
    auto x = input(c, width, tokens);
    auto residual = input(c, width, streams, tokens), gate = input(c, width, streams, tokens);
    auto post = input(c, streams, tokens);
    check(c, ggml_dsv4_hc_pre_gated(c, residual, gate, 0.25f), threads);
    check(c, ggml_dsv4_hc_pre(c, residual, post), threads);
    check(c, ggml_dsv4_hc_post(c, x, residual, post, nullptr), threads);
    check(c, ggml_dsv4_hc_post(c, x, residual, post, input(c, streams, streams, tokens)), threads);
    for (int experts : {1, 4, 8}) {
        auto values = input(c, width, experts, tokens);
        check(c, ggml_mul(c, values, input(c, 1, experts, tokens)), threads);
        check(c, ggml_mul(c, values, input(c, 1, 1, 1)), threads);
    }
}

// Qwen4 materializes [window + tokens, channels] from a transposed view.
// Cover both history lengths, padded input and non-specialized layouts.
void conv_rows(int threads, int columns, int channels, int padding) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({4u << 20, nullptr, false}), ggml_free);
    auto c = ctx.get();
    auto raw = input(c, channels + padding, columns);
    auto rows = ggml_view_2d(c, raw, channels, columns, raw->nb[1], 0);
    check(c, ggml_cont(c, ggml_transpose(c, rows)), threads);
}

// The output is x itself. Restore x before running the second graph.
void overlapping_scale(int threads, int index) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({4u << 20, nullptr, false}), ggml_free);
    auto c = ctx.get();
    auto x = input(c, 2048, 1);
    auto scale = ggml_view_1d(c, x, 1, index * sizeof(float));
    auto z = ggml_mul_inplace(c, x, scale);
    auto graph = ggml_new_graph(c);
    ggml_build_forward_expand(graph, z);
    auto data = static_cast<float *>(x->data);
    std::vector<float> original(data, data + 2048);
    run(graph, threads, true);
    std::vector<float> expected(data, data + 2048);
    std::copy(original.begin(), original.end(), data);
    run(graph, threads, false);
    if (memcmp(expected.data(), data, ggml_nbytes(z))) throw std::runtime_error("aliased scale changed");
    compared += expected.size();
}

enum class Case { distinct, lowTie, tie, cutoff, mixed, infinite, exported, shifted, wider, multiple, ascending };

void routing(int tokens, int threads, Case kind, bool optimized) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({4u << 20, nullptr, false}), ggml_free);
    auto c = ctx.get();
    auto x = input(c, 256, tokens);
    for (int r = 0; r < tokens; ++r) {
        auto p = static_cast<float *>(x->data) + r * 256;
        std::iota(p, p + 256, -130.0f);
        if (kind == Case::tie || (kind == Case::mixed && r == 1)) p[254] = p[255];
        if (kind == Case::lowTie) p[0] = p[1];
        if (kind == Case::cutoff) p[247] = p[248];
        if (kind == Case::infinite) p[123] = std::numeric_limits<float>::infinity();
        std::shuffle(p, p + 256, rng);
    }
    auto graph = ggml_new_graph(c);
    auto z = ggml_argsort(c, x, kind == Case::ascending ? GGML_SORT_ORDER_ASC : GGML_SORT_ORDER_DESC);
    if (kind == Case::exported) ggml_set_output(z);
    auto view =
        ggml_view_2d(c, z, kind == Case::wider ? 9 : 8, tokens, z->nb[1], kind == Case::shifted ? sizeof(int32_t) : 0);
    ggml_build_forward_expand(graph, view);
    if (kind == Case::multiple) ggml_build_forward_expand(graph, ggml_dup(c, z));
    run(graph, threads, true);
    std::vector<int32_t> expected(256 * tokens);
    memcpy(expected.data(), z->data, ggml_nbytes(z));
    memset(z->data, 0xff, ggml_nbytes(z));
    run(graph, threads, false);
    const auto actual = static_cast<const int32_t *>(z->data);
    for (int r = 0; r < tokens; ++r) {
        const bool skipTail = optimized && tokens <= 8 && (kind == Case::distinct || kind == Case::lowTie);
        int count = skipTail ? 8 : (kind == Case::mixed ? 8 : 256);
        if (memcmp(actual + r * 256, expected.data() + r * 256, count * sizeof(int32_t)))
            throw std::runtime_error("sort order changed");
        if (skipTail) {
            if (actual[r * 256 + 8] != -1) throw std::runtime_error("partial sort was not used");
            ++partial;
        }
        compared += count;
    }
}
} // namespace

int main(int argc, char **argv) {
    const bool optimized = !(argc == 2 && !strcmp(argv[1], "--unfused"));
    ggml_cpu_init();
#ifdef QWEN_DEPTH
    // Opt in only for the library containing the multi-row FloatPair path.
    // Older controls legitimately use a different reduction for n=4.
    if (argc == 2 && !strcmp(argv[1], "--float-multi")) {
        qwen_depth_test_graphs(true);
        #ifdef QWEN_WIDE
        constexpr int max_tokens = 8;
        #else
        constexpr int max_tokens = 4;
        #endif
        for (int tokens = 3; tokens <= max_tokens; ++tokens) {
            projection(GGML_TYPE_F32, 256, 8, tokens);
            for (int rows : {128, 512, 2048, 8192})
                projection(GGML_TYPE_BF16, rows, 8, tokens);
        }
#ifdef QWEN_DEPTH_CORE
        for (int tokens = 2; tokens <= 4; ++tokens) {
            for (int probe : {1, 2}) {
                const int before = expanded[tokens][probe == 1];
                projection(GGML_TYPE_BF16, 512, 8, tokens, probe);
                if (expanded[tokens][probe == 1] != before + 1)
                    throw std::runtime_error("BF16 expansion or exponent guard did not run");
            }
        }
#endif
        printf("FloatPair: %zu values identical to independent single-token GEMVs\n", compared);
        return 0;
    }
#endif
    for (int rows : {128, 512, 2048, 8192}) projection(GGML_TYPE_BF16, rows, 8);
    for (int workers : {4, 8}) {
        projection(GGML_TYPE_F32, 256, workers);
        projection(GGML_TYPE_BF16, 128, workers, 1);
    }
    projection(GGML_TYPE_F32, 257, 8);
    for (int threads : {1, 3, 8}) {
        for (int t : {1, 2, 3, 8, 9}) {
            floating(t, threads, 2048, 4);
            for (auto kind : {Case::distinct, Case::lowTie, Case::tie, Case::cutoff, Case::mixed, Case::infinite,
                              Case::exported,
                              Case::shifted, Case::wider, Case::multiple, Case::ascending})
                routing(t, threads, kind, optimized);
        }
        floating(2, threads, 513, 3);
        for (int columns : {3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14}) {
            conv_rows(threads, columns, 8192, 0);
            conv_rows(threads, columns, 8192, 13);
        }
        conv_rows(threads, 5, 8191, 0);
        for (int i : {0, 32, 1024, 2047}) overlapping_scale(threads, i);
    }
    printf("SmallOps: %zu values identical, %d rows used partial sort\n", compared, partial);
}
