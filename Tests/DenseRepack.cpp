// Exercise the linked CPU_REPACK backend without a model. For each matrix,
// all worker counts use the same repacked weights, input, and GGML graph.
#include "RepackFixture.h"
#ifdef QWEN_DEPTH
#include "Depth.h"
static bool depthTest = false;
#endif

struct Shape {
    ggml_type type;
    int width;
    int columns;
};

static int graphs = 0, compared = 0;

#ifdef QWEN_WIDE
// The draft projection has eight rows even when verifying only two tokens.
// Test real pools before enabling the graph fixtures' global test override.
static bool check_windows() {
    using Pool = std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)>;
    auto cfg = ggml_threadpool_params_default(1);
    Pool a(ggml_threadpool_new(&cfg), ggml_threadpool_free);
    Pool b(ggml_threadpool_new(&cfg), ggml_threadpool_free);
    if (!a || !b) return false;
    qwen_depth_enable(b.get(), true);
    qwen_wide_set(a.get(), 8);
    if (qwen_wide_enabled(a.get(), 8)) return false;
    qwen_depth_enable(a.get(), true);
    for (int requested : {8, 5, 6, 7, 4, 9, 0}) {
        qwen_wide_set(a.get(), requested);
        for (int rows = 1; rows <= 9; ++rows) {
            const bool expected = requested == rows && rows >= 5 && rows <= 8;
            if (qwen_wide_enabled(a.get(), rows) != expected ||
                qwen_wide_enabled(b.get(), rows)) return false;
        }
    }
    return true;
}
#endif

#ifdef QWEN_TEST_PAIR
// Only worker 0 calls this, and the caller checks it after graph completion.
static int dispatches, dispatched_type;
#ifdef QWEN_EIGHT
static int wide_dispatches;
extern "C" void qwen_test_eight() { ++wide_dispatches; }
#endif
extern "C" void qwen_test_pair(int type) {
    ++dispatches;
    dispatched_type = type;
}
#endif

static void check(ggml_backend_t cpu, ggml_backend_buffer_type_t repack, Shape shape,
                  std::FILE * pack_sample, std::FILE *outputs) {
    const auto [type, width, columns] = shape;
    std::mt19937 rng(731 + width + columns);
    // Allocate only the weight in this buffer. Creating the graph tensors
    // first would also initialize their storage with the repack interface.
    Context model(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    if (!model) throw std::runtime_error("weight context allocation failed");
    auto * weights = ggml_new_tensor_2d(model.get(), type, width, columns);
    Buffer packed(ggml_backend_alloc_ctx_tensors_from_buft(model.get(), repack), ggml_backend_buffer_free);
    if (!packed || !weights->buffer || ggml_backend_buffer_get_type(weights->buffer) != repack || !weights->extra) {
        throw std::runtime_error("CPU_REPACK tensor traits unavailable");
    }
    ggml_backend_buffer_set_usage(packed.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill_weights(weights, rng);

    if (pack_sample && std::fwrite(weights->data, 1, 4096, pack_sample) != 4096)
        throw std::runtime_error("cannot save packed sample");

#ifdef QWEN_DEPTH
    const bool multi = depthTest;
    #ifdef QWEN_WIDE
    const std::vector<int> batches = {1, 2, 3, 4, 5, 6, 7, 8};
    #else
    const std::vector<int> batches = {1, 2, 3, 4};
    #endif
#else
    const bool multi = false;
    const std::vector<int> batches = outputs ? std::vector<int>{1, 2, 3, 4, 5, 8, 32} : std::vector<int>{1, 2};
#endif
    for (int rows : batches) {
        Context ctx(ggml_init({64 * 1024, nullptr, true}), ggml_free);
        if (!ctx) throw std::runtime_error("graph context allocation failed");
        auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, rows);
        auto * output = ggml_mul_mat(ctx.get(), weights, input);
        auto * graph = ggml_new_graph_custom(ctx.get(), 8, false);
        ggml_build_forward_expand(graph, output);
        Buffer data(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu), ggml_backend_buffer_free);
        if (!data || !ggml_backend_supports_op(cpu, output)) {
            throw std::runtime_error("CPU_REPACK MUL_MAT unavailable");
        }
        std::vector<float> x(width * rows), result(columns * rows), reference;
        for (float & value : x) value = (int(rng() % 4095) - 2047) / 1024.f;
        ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
#if defined(QWEN_WIDE)
        // Check against independent one-token GEMVs in addition to the
        // one-thread batched implementation. Both must agree bit for bit.
        std::vector<float> single;
        if (multi) {
            Context tiny(ggml_init({64 * 1024, nullptr, true}), ggml_free);
            if (!tiny) throw std::runtime_error("missing reference context");
            auto *row = ggml_new_tensor_2d(tiny.get(), GGML_TYPE_F32, width, 1);
            auto *vector = ggml_mul_mat(tiny.get(), weights, row);
            auto *step = ggml_new_graph_custom(tiny.get(), 8, false);
            ggml_build_forward_expand(step, vector);
            Buffer storage(ggml_backend_alloc_ctx_tensors(tiny.get(), cpu), ggml_backend_buffer_free);
            if (!storage) throw std::runtime_error("missing reference buffer");
            ggml_backend_cpu_set_n_threads(cpu, 1);
            single.resize(columns * rows);
            for (int t = 0; t < rows; ++t) {
                ggml_backend_tensor_set(row, x.data() + t*width, 0, width*sizeof(float));
                if (ggml_backend_graph_compute(cpu, step) != GGML_STATUS_SUCCESS)
                    throw std::runtime_error("independent reference GEMV failed");
                ggml_backend_tensor_get(vector, single.data() + t*columns, 0, columns*sizeof(float));
            }
        }
#endif

        // The one-thread path uses the original scheduling. Run 8 workers
        // twice with a poisoned output to catch missing or unstable chunks.
        for (int workers : {1, 2, 3, 4, 5, 6, 7, 8, 8}) {
#ifdef QWEN_TEST_PAIR
            const int before = dispatches;
#ifdef QWEN_EIGHT
            const int before_wide = wide_dispatches;
#endif
#endif
            ggml_backend_cpu_set_n_threads(cpu, workers);
            ggml_backend_tensor_memset(output, 0xff, 0, ggml_nbytes(output));
            if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("CPU graph execution failed");
            }
            ++graphs;
#ifdef QWEN_TEST_PAIR
#ifdef QWEN_IOS_FAST
            const bool eligible_workers = workers == 8 || workers == 4;
#else
            const bool eligible_workers = workers == 8;
#endif
            const bool expect_pair = rows >= 2 && (multi || rows == 2) && eligible_workers;
#ifdef QWEN_EIGHT
            if (wide_dispatches != before_wide + int(expect_pair && rows == 8 && columns >= 260))
                throw std::runtime_error("incorrect eight-row dispatch");
#endif
            if (dispatches != before + int(expect_pair) || (expect_pair && dispatched_type != type)) {
                throw std::runtime_error("incorrect dense kernel dispatch");
            }
#endif
            ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
#if defined(QWEN_WIDE)
            if (multi && std::memcmp(single.data(), result.data(), result.size()*sizeof(float)))
                throw std::runtime_error("output bits differ from independent single-token GEMV");
#endif
            if (outputs) {
                // For mixed GEMM/GEMV tails compare identical scheduling in
                // two builds. Their in-memory layouts must be different.
                if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }) ||
                    std::fwrite(result.data(), sizeof(float), result.size(), outputs) != result.size())
                    throw std::runtime_error("invalid layout output");
                continue;
            }
            if (workers == 1) {
                if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); })) {
                    throw std::runtime_error("nonfinite one-thread reference");
                }
                reference = result;
                continue;
            }
            for (int i = 0; i < columns * rows; ++i) {
                if (std::memcmp(&result[i], &reference[i], sizeof(float))) {
                    std::fprintf(stderr, "rows=%d threads=%d output=(%d,%d) expected=%a actual=%a\n",
                                 rows, workers, i/columns, i%columns, reference[i], result[i]);
                    throw std::runtime_error("output bits differ from one thread");
                }
                ++compared;
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc != 1 && (argc != 4 || std::strcmp(argv[1], "--layout"))) return 2;
#ifdef QWEN_WIDE
    if (!check_windows()) {
        std::fprintf(stderr, "Incorrect width or threadpool for speculative verification\n");
        return 1;
    }
#endif
    std::unique_ptr<std::FILE, decltype(&std::fclose)> pack(
        argc == 4 ? std::fopen(argv[2], "wb") : nullptr, std::fclose);
    std::unique_ptr<std::FILE, decltype(&std::fclose)> outputs(
        argc == 4 ? std::fopen(argv[3], "wb") : nullptr, std::fclose);
    if (argc == 4 && (!pack || !outputs)) return 2;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
    auto repack = cpu ? repack_type(cpu.get()) : nullptr;
    if (!repack) {
        std::fprintf(stderr, "CPU_REPACK not registered in this CPU backend\n");
        return 1;
    }
    const Shape shapes[] = {
#ifdef QWEN_STREAM
        // Split nine K blocks unevenly among eight workers. Also hit the
        // 32-block scratch limit and a nonuniform dynamic column split.
        {GGML_TYPE_Q4_K, 2304, 2048}, {GGML_TYPE_Q5_K, 2304, 2304},
        {GGML_TYPE_Q4_K, 8192, 2048}, {GGML_TYPE_Q5_K, 8192, 512},
        {GGML_TYPE_Q5_K, 4096, 2048}, {GGML_TYPE_Q8_0, 8192, 2560},
#endif
        {GGML_TYPE_Q4_K, 256, 8192}, {GGML_TYPE_Q4_K, 2048, 12288}, {GGML_TYPE_Q4_K, 4096, 2048},
        {GGML_TYPE_Q4_K, 2048, 2304}, // 72 groups of 32 outputs split unevenly among 32 tasks
        {GGML_TYPE_Q5_K, 2048, 512}, {GGML_TYPE_Q5_K, 512, 2048}, {GGML_TYPE_Q5_K, 2048, 8192},
        {GGML_TYPE_Q8_0, 8192, 260}, {GGML_TYPE_Q8_0, 2048, 64}
    };
    for (auto shape : shapes) {
        if (outputs && (shape.type != GGML_TYPE_Q4_K || shape.width != 2048)) continue;
        try {
            check(cpu.get(), repack, shape, pack.get(), outputs.get());
#ifdef QWEN_DEPTH
            qwen_depth_test_graphs(depthTest = true);
            check(cpu.get(), repack, shape, nullptr, nullptr);
            qwen_depth_test_graphs(depthTest = false);
#endif
        } catch (const std::exception & e) {
            std::fprintf(stderr, "%s %d -> %d: %s\n", ggml_type_name(shape.type), shape.width, shape.columns, e.what());
            return 1;
        }
    }
    if (outputs) {
        if (std::fflush(pack.get()) || std::fflush(outputs.get()) || !graphs) return 1;
        std::printf("Q4_K layout: %d graph runs, %ld FP32 outputs\n", graphs, std::ftell(outputs.get())/long(sizeof(float)));
        return 0;
    }
    std::printf("CPU_REPACK passed: %d graph runs, %d FP32 outputs matched one thread bit for bit.\n", graphs, compared);
#ifdef QWEN_TEST_PAIR
    std::printf("Observed %d fast-path dispatches across Q4_K, Q5_K and Q8_0.\n", dispatches);
#endif
}
