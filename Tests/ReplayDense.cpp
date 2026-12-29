// Isolate the quantized dense projections in a saved b13721 verification graph.
// Reuse the actual model's transformed weights, with synthetic inputs. No
// activation, tensor, model or answer is saved by this program.
#include "RepackFixture.h"
#include "Depth.h"
#include "gguf.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <fstream>
#include <string>
#include <set>
#include <vector>
#include <map>

extern "C" void qwen_stream_select(int mode);
extern "C" size_t qwen_stream_seen(void);
extern "C" size_t qwen_stream_shared(void);
using Clock = std::chrono::steady_clock;
static void require(bool valid, const char *reason) {
    if (!valid) throw std::runtime_error(reason);
}
using Tensor = ggml_tensor *;

static void run(const char *file, const char *list, int rounds) {
#if defined(QWEN_LINEAR_TRIAL)
    const std::vector<int> modes = {0,1,2,3};
    require(rounds % modes.size() == 0, "unbalanced linear modes");
#else
    const std::vector<int> modes = {0, 1};
#endif
    ggml_cpu_init();
    ggml_context *meta = nullptr;
    auto *src = gguf_init_from_file(file, {true, &meta});
    require(src && meta, "GGUF");
    int fd = open(file, O_RDONLY);
    struct stat info;
    require(fd >= 0 && !fstat(fd, &info) && info.st_size > 0, "stat");
    const size_t size = info.st_size;
    char *map = (char *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    require(map != MAP_FAILED, "map");
    auto cfg = ggml_threadpool_params_default(8);
    cfg.poll = 1;
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&cfg),
                                                                           ggml_threadpool_free);
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
    require(cpu && pool, "worker init");
    qwen_depth_enable(pool.get(), true);
    ggml_backend_cpu_set_n_threads(cpu.get(), 8);
    ggml_backend_cpu_set_threadpool(cpu.get(), pool.get());
    auto repack = repack_type(cpu.get());
    require(repack, "CPU_REPACK");
    Context model(ggml_init({4u << 20, nullptr, true}), ggml_free);
    std::ifstream input(list);
    std::string name;
    std::vector<Tensor> weights;
    std::vector<const void *> addresses;
    std::set<std::string> used;
    size_t bytes = 0;
    std::map<std::string, std::vector<Tensor>> sets;
    while (input >> name) {
        auto *t = ggml_get_tensor(meta, name.c_str());
        const int64_t id = gguf_find_tensor(src, name.c_str());
        require(t && ggml_n_dims(t) == 2 && id >= 0 && used.insert(name).second,
                "dense tensor missing or repeated");
        const size_t offset = gguf_get_data_offset(src) + gguf_get_tensor_offset(src, id);
        require(offset < size && ggml_nbytes(t) <= size - offset, "weight range");
        auto *w = ggml_new_tensor_2d(model.get(), t->type, t->ne[0], t->ne[1]);
        ggml_set_name(w, name.c_str());
        weights.push_back(w);
        addresses.push_back(map + offset);
        bytes += ggml_nbytes(w);
        std::string key =
            std::string(ggml_type_name(w->type)) + "_" + std::to_string(w->ne[0]) + "x" + std::to_string(w->ne[1]);
        sets[key].push_back(w);
    }
    const std::map<std::string, size_t> sizes = {
        {"q4_K_256x8192", 80},  {"q4_K_2048x12288", 30}, {"q4_K_4096x2048", 30}, {"q4_K_2048x248320", 1},
        {"q5_K_2048x512", 100}, {"q5_K_512x2048", 40},   {"q5_K_2048x8192", 10}, {"q5_K_4096x2048", 10},
        {"q8_0_8192x260", 80},  {"q8_0_2048x64", 30},    {"q8_0_8192x256", 1},   {"q8_0_256x8192", 1}};
    require(weights.size() == 413 && sets.size() == sizes.size() && bytes == 1410285568ul,
            "incorrect matrix count or size");
    for (const auto &entry : sizes)
        require(sets.at(entry.first).size() == entry.second, "wrong projection count");
    Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(model.get(), repack), ggml_backend_buffer_free);
    require(bool(storage), "repack storage");
    ggml_backend_buffer_set_usage(storage.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (size_t i = 0; i < weights.size(); ++i) {
        auto *w = weights[i];
        require(w->buffer && ggml_backend_buffer_get_type(w->buffer) == repack && w->extra, "cannot repack");
        ggml_backend_tensor_set(w, addresses[i], 0, ggml_nbytes(w));
    }
    munmap(map, size);
    ggml_free(meta);
    gguf_free(src);
    std::printf("model %zu matrices %zu bytes\n", weights.size(), bytes);
    sets["full"] = weights;
    for (int rows : {2, 3, 4}) {
        Context ctx(ggml_init({8u << 20, nullptr, true}), ggml_free);
        std::map<Tensor, Tensor> out;
        std::mt19937 rand(1807 + rows);
        int index = 0;
        for (auto *w : weights) {
            auto *x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, w->ne[0], rows);
            auto *z = ggml_mul_mat(ctx.get(), w, x);
            require(ggml_backend_supports_op(cpu.get(), z), "unsupported projection");
            out.emplace(w, z);
        }
        Buffer data(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu.get()), ggml_backend_buffer_free);
        require(bool(data), "data");
        for (auto *w : weights) {
            auto *x = out.at(w)->src[1];
            std::vector<float> a(ggml_nelements(x));
            for (auto &value : a)
                value = (int(rand() % 65535) - 32767) / 16384.f;
            if (++index % 7 == 0) std::fill_n(a.begin(), 256, 0.f);
            ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
        }
        for (const auto &entry : sets) {
            const auto &key = entry.first;
            const auto &group = entry.second;
            auto *graph = ggml_new_graph_custom(ctx.get(), group.size() * 4 + 16, false);
            size_t elements = 0;
            for (auto *w : group) {
                ggml_build_forward_expand(graph, out.at(w));
                elements += ggml_nelements(out.at(w));
            }
            require(ggml_graph_n_nodes(graph) == int(group.size()), "projection graph width");
            std::vector<float> ref(elements);
            auto check = [&](bool first) {
                auto *p = ref.data();
                for (auto *w : group) {
                    auto *z = out.at(w);
                    if (first)
                        std::memcpy(p, z->data, ggml_nbytes(z));
                    else if (std::memcmp(p, z->data, ggml_nbytes(z))) {
                        std::fprintf(stderr, "Mismatch %s %d rows\n", w->name, rows);
                        throw std::runtime_error("non-identical results");
                    }
                    p += ggml_nelements(z);
                }
                if (first)
                    require(std::all_of(ref.begin(), ref.end(), [](float v) { return std::isfinite(v); }),
                            "nonfinite");
            };
            auto expected_for = [&](int mode) -> size_t {
#ifdef QWEN_LINEAR_COMBINED
                const bool a = key == "q4_K_2048x12288" || key == "q4_K_4096x2048";
                const size_t q4 = key == "full" ? 60 : a ? group.size() : 0;
                const size_t q8 = key == "full" ? 80 : key == "q8_0_8192x260" ? group.size() : 0;
                return (mode & 1 ? q4 : 0) + (mode & 2 ? q8 : 0);
#elif defined(QWEN_LINEAR_TRIAL)
                const bool fast = key == "q4_K_2048x12288" || key == "q4_K_4096x2048" || key == "q4_K_2048x248320";
                return !mode ? 0 : key == "full" ? 61 : fast ? group.size() : 0;
#else
                if (mode != 1 && mode != 3) return 0;
                const bool fast = key == "q4_K_2048x12288" || key == "q4_K_4096x2048" || key == "q4_K_2048x248320" ||
                                  key == "q5_K_2048x8192" || key == "q5_K_4096x2048" || key == "q8_0_8192x260" ||
                                  (key == "q5_K_2048x512" && rows == 3);
                return key == "full" ? (rows == 3 ? 261 : 161) : fast ? group.size() : 0;
#endif
            };
            auto execute = [&](int mode, int n) {
                qwen_stream_select(mode);
                const auto start = Clock::now();
                for (int j = 0; j < n; ++j)
                    require(ggml_backend_graph_compute(cpu.get(), graph) == GGML_STATUS_SUCCESS, "graph");
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / n;
                if (qwen_stream_seen() != n * group.size()) {
                    std::fprintf(stderr, "dispatches %s expected %zu actual %zu\n", key.c_str(), n * group.size(),
                                 qwen_stream_seen());
                    throw std::runtime_error("dispatch count");
                }
                const size_t shared = qwen_stream_shared();
                require(shared == n * expected_for(mode), "wrong projection dispatch count");
                return ms;
            };
            execute(0, 1);
            check(true);
            for (int mode : {1, 2, 3}) {
                for (auto *w : group)
                    std::memset(out.at(w)->data, 0xff, ggml_nbytes(out.at(w)));
                execute(mode, 1);
                check(false);
            }
            std::vector<std::vector<double>> times(modes.size());
            const int repeat = key == "full" ? 1 : group.size() == 1 && elements < 100000 ? 48 : 2;
            for (int r = 0; r < rounds; ++r) {
                for (size_t i = 0; i < modes.size(); ++i) {
                    auto k = (i + r) % modes.size();
                    times[k].push_back(execute(modes[k], repeat));
                    check(false);
                }
            }
            for (size_t i = 0; i < modes.size(); ++i) {
                std::printf("shape %s rows %d count %zu values %zu mode %d shared %zu ms", key.c_str(), rows,
                            group.size(), elements, modes[i], expected_for(modes[i]));
                for (double ms : times[i])
                    std::printf(" %.6f", ms);
                std::puts("");
            }
            std::fflush(stdout);
        }
    }
}
int main(int argc, char **argv) {
    try {
        require(argc == 4, "model list rounds");
        int rounds = std::stoi(argv[3]);
        require(rounds >= 2 && rounds <= 64 && rounds % 2 == 0, "unbalanced modes");
        run(argv[1], argv[2], rounds);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ReplayDense: %s\n", e.what());
        return 1;
    }
}
