// Compare every score, including bands handled by the middle workers.
// Link the production repack translation unit with only the mask source
// redirected. There is no dependency on the actual 35B model files.
#include "RepackFixture.h"

namespace {
constexpr int width = 2048;
constexpr int vocab = 248320;
constexpr uint64_t tail = 1ULL << 60;
thread_local uint64_t selection;
}

extern "C" uint64_t test_active_mask() { return selection; }

int main() {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
    auto repack = cpu ? repack_type(cpu.get()) : nullptr;
    if (!repack) throw std::runtime_error("missing CPU_REPACK");
    Context model(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    auto *weights = ggml_new_tensor_2d(model.get(), GGML_TYPE_Q4_K, width, vocab);
    Buffer packed(ggml_backend_alloc_ctx_tensors_from_buft(model.get(), repack), ggml_backend_buffer_free);
    if (!packed || !weights->extra) throw std::runtime_error("missing Q4_K repack traits");
    ggml_backend_buffer_set_usage(packed.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(173);
    fill_weights(weights, rng);

    Context ctx(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    auto *input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 1);
    auto *z = ggml_mul_mat(ctx.get(), weights, input);
    auto *graph = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_build_forward_expand(graph, z);
    Buffer storage(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu.get()), ggml_backend_buffer_free);
    if (!storage || !ggml_backend_supports_op(cpu.get(), z)) throw std::runtime_error("unsupported graph");
    std::vector<float> x(width), ref(vocab), scores(vocab);
    int retained = 0, masked = 0;
    auto run = [&](bool draft, int threads, uint64_t mask) {
        ggml_set_name(z, draft ? "qwen4-mtp-head" : "result_output");
        ggml_backend_cpu_set_n_threads(cpu.get(), threads);
        ggml_backend_tensor_memset(z, 0xff, 0, ggml_nbytes(z));
        selection = mask;
        if (ggml_backend_graph_compute(cpu.get(), graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("head graph failed");
        ggml_backend_tensor_get(z, scores.data(), 0, ggml_nbytes(z));
    };
    for (int round = 0; round < 3; ++round) {
        for (float &v : x) v = round == 0 ? 0.f : (int(rng()%4095) - 2047)/1024.f;
        ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
        run(false, 8, 0);
        ref = scores;
        auto check = [&](bool draft, int workers, uint64_t mask) {
            run(draft, workers, mask);
            for (int i = 0; i < vocab; ++i) {
                if (draft && workers == 8 && mask && !(mask & (1ULL << (i / 4096)))) {
                    if (scores[i] != -INFINITY) throw std::runtime_error("unexpected non-selected score");
                    ++masked;
                } else {
                    if (!std::isfinite(scores[i]) || std::memcmp(&scores[i], &ref[i], sizeof(float)))
                        throw std::runtime_error("retained or target score changed");
                    ++retained;
                }
            }
        };
        for (uint64_t mask : {tail | 1ULL, tail | (1ULL << 59), tail | 0x555555555555555ULL,
                              tail | 0xaaaaaaaaaaaaaaaULL, tail | 0xffffffULL}) {
            check(true, 8, mask);
            check(false, 8, mask);
        }
        check(true, 4, tail | 1);
        check(true, 8, 0);
    }
    std::printf("Draft head: %d exact full/retained scores, %d excluded scores at -inf.\n", retained, masked);
}
