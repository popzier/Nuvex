// Standalone greedy DFlash2 benchmark for the b13721 arm64 simulator library.
// Swift owns a fresh target context per question and initializes llama.cpp.
#include "DFlash.h"
#include "QwenSim.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if !TARGET_OS_SIMULATOR
#error "This driver is for the standalone iOS simulator benchmark"
#endif

// b13721 src/llama-ext.h. This staging API has C++ linkage, not a C export.
bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value);

#ifdef QWEN_DFLASH_PAIR
// One synchronous request per process. Only enable the 5..8-row layout
// during target verification. Prefill and draft graphs retain their layouts.
static std::atomic<bool> verifying{false};
extern "C" bool qwen_dflash_verifying() { return verifying.load(); }
struct VerificationScope {
    VerificationScope() { verifying.store(true); }
    ~VerificationScope() { verifying.store(false); }
};
#endif

struct qwen_dflash {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::vector<int32_t> layers;
    int width, block, top_k, vocab;
    llama_token mask;
    bool attention_input, causal;
};

namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
thread_local char error_message[512];

double since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void require(bool condition, const char * reason) {
    if (!condition) throw std::runtime_error(reason);
}

std::string metadata(const llama_model * model, const char * key, const char * fallback) {
    char value[64] = {};
    const int n = llama_model_meta_val_str(model, key, value, sizeof(value));
    if (n < 0) return fallback;
    if (size_t(n) >= sizeof(value)) throw std::runtime_error(std::string("Invalid metadata: ") + key);
    return value;
}

struct Batch {
    llama_context * ctx;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> data;

    explicit Batch(llama_context * ctx) : ctx(ctx), data(llama_batch_ext_init(ctx), llama_batch_ext_free) {
        require(data != nullptr, "Cannot allocate extended batch");
    }

    void position(int index, llama_pos pos) {
        const llama_pos axes[] = {pos, pos, pos, 0};
        require(index >= 0 && llama_batch_ext_set_pos(data.get(), index, axes), "Invalid batch entry or position");
    }

    void process(const char * phase) {
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, data.get());
        if (rc != 0) throw std::runtime_error(std::string(phase) + " failed, llama_process=" + std::to_string(rc));
        llama_synchronize(ctx);
    }

    void tokens(const llama_token * ids, int count, llama_pos first, int outputs, const char * phase) {
        llama_batch_ext_clear(data.get());
        for (int i = 0; i < count; ++i) {
            const int idx = llama_batch_ext_add_token(data.get(), 0, ids[i]);
            position(idx, first + i);
            if (i >= count - outputs) {
                require(llama_batch_ext_set_output_logits(data.get(), idx, true), "Cannot request target logits");
            }
        }
        process(phase);
    }
};

// DFlash2 packs candidate IDs followed by a K-by-K transition matrix in
// each h_nextn row. The predecessor is the index within the previous row.
Tokens select(const qwen_dflash & model, const float * lattice, int depth, const llama_vocab * vocab) {
    require(lattice != nullptr, "DFlash2 selector returned no h_nextn rows");
    Tokens result;
    result.reserve(depth);
    int previous = 0;
    for (int i = 1; i <= depth; ++i) {
        const float * row = lattice + size_t(i) * model.width;
        const float * scores = row + (previous + 1) * model.top_k;
        previous = int(std::max_element(scores, scores + model.top_k) - scores);
        const float id = row[previous];
        require(std::isfinite(scores[previous]) && id >= 0 && id < model.vocab && id == std::floor(id),
                "Invalid DFlash2 selector score or token ID");
        result.push_back(llama_token(id));
        if (llama_vocab_is_eog(vocab, result.back())) break;
    }
    return result;
}

void execute(qwen_dflash & d, llama_context * target, const int32_t * prompt, int n_prompt,
             int limit, int depth, int threads, ggml_threadpool * pool, void * user, qwen_dflash_callback on_result) {
    const auto start = Clock::now();
    require(target && prompt && n_prompt > 0 && limit > 0 && threads > 0 && threads <= GGML_MAX_N_THREADS &&
            on_result, "Invalid target, prompt, limits, threads or callback");
    require(depth >= 1 && depth < d.block, "Requested depth exceeds the trained DFlash2 block");
    const auto * main_model = llama_get_model(target);
    const auto * vocab = llama_model_get_vocab(main_model);
    require(vocab && llama_vocab_n_tokens(vocab) == d.vocab && llama_model_n_embd(main_model) == d.width,
            "Incompatible target vocabulary size or embedding width");
    require(llama_n_seq_max(target) == 1 && llama_n_rs_seq(target) >= uint32_t(depth) &&
            llama_n_ubatch(target) > uint32_t(depth) && llama_n_batch(target) > uint32_t(depth) &&
            int64_t(n_prompt) + limit <= llama_n_ctx_seq(target), "Target batch, context or rollback capacity too small");
    require(llama_get_memory(target) && llama_memory_seq_pos_max(llama_get_memory(target), 0) < 0,
            "DFlash2 requires an unused target context");
    for (int i = 0; i < n_prompt; ++i) {
        require(prompt[i] >= 0 && prompt[i] < d.vocab, "Prompt contains an invalid token");
    }
    for (int layer : d.layers) {
        require(layer >= 0 && layer < llama_model_n_layer(main_model), "Target layer index out of range");
    }

    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> owned_pool(nullptr, ggml_threadpool_free);
    if (!pool) {
        auto pool_params = ggml_threadpool_params_default(threads);
        pool_params.poll = 1;
        owned_pool.reset(ggml_threadpool_new(&pool_params));
        pool = owned_pool.get();
        require(pool != nullptr, "Cannot allocate DFlash2 CPU pool");
    }
    auto p = llama_context_default_params();
    p.ctx_other = target;
    p.n_ctx = llama_n_ctx(target);
    p.n_batch = llama_n_batch(target);
    p.n_ubatch = llama_n_ubatch(target);
    p.n_threads = p.n_threads_batch = threads;
    p.n_outputs_max = p.n_outputs_max_per_seq = depth + 1;
    p.n_rs_seq = 0;
    p.moe_cache_size = 0;
    p.offload_kqv = p.op_offload = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(d.model.get(), p), llama_free);
    require(ctx != nullptr, "Cannot initialize DFlash2 draft context");
    auto * draft = ctx.get();
    llama_attach_threadpool(draft, pool, nullptr);
    for (int layer : d.layers) llama_set_embeddings_layer_inp(target, layer, true);
    require(llama_set_embeddings_layer_inp_attn(target, d.attention_input), "Target has no attention-input tap");

    // The direct layer buffer stores layers in ascending order. Preserve the
    // GGUF's order explicitly if the direct path isn't supported.
    const bool ordered = std::adjacent_find(d.layers.begin(), d.layers.end(),
        [](int a, int b) { return a >= b; }) == d.layers.end();
    if (ordered) llama_set_embeddings_layer_inp_dev(target, true);
    const bool direct = ordered && llama_supports_embd_row(draft);
    if (!direct) llama_set_embeddings_layer_inp_dev(target, false);
    llama_set_embeddings_nextn(draft, true, false);
    llama_set_causal_attn(draft, d.causal);

    Batch main(target), noise(draft), inject(draft);
    const int chunk = int(std::min({llama_n_ubatch(target), llama_n_ubatch(draft),
                                    llama_n_batch(target), llama_n_batch(draft)}));
    require(chunk > depth, "Draft cannot process a block in one microbatch");
    const size_t stride = size_t(d.width) * d.layers.size();
    std::vector<float> features;
    auto commit = [&](int pos, int count) {
        if (!direct) {
            features.resize(size_t(count) * stride);
            for (size_t k = 0; k < d.layers.size(); ++k) {
                const float * layer = llama_get_embeddings_layer_inp(target, d.layers[k]);
                require(layer != nullptr, "Missing requested target layer features");
                for (int i = 0; i < count; ++i) {
                    std::copy_n(layer + size_t(i) * d.width, d.width,
                                features.data() + i * stride + k * d.width);
                }
            }
        }
        llama_batch_ext_clear(inject.data.get());
        for (int i = 0; i < count; ++i) {
            int idx = direct ? llama_batch_ext_add_embd_row(inject.data.get(), 0, i) :
                llama_batch_ext_add_embd(inject.data.get(), 0, {features.data() + i * stride, 1, stride});
            inject.position(idx, pos + i);
        }
        inject.process("DFlash2 feature injection");
    };

    auto sample = [&](int i) {
        const float * logits = llama_get_logits_ith(target, i);
        require(logits != nullptr, "Missing target logits");
        const auto id = qwen_sim_greedy(logits, d.vocab);
        require(id >= 0 && id < d.vocab && std::isfinite(logits[id]), "Invalid target logits");
        return id;
    };
    for (int pos = 0; pos < n_prompt; pos += chunk) {
        const int count = std::min(chunk, n_prompt - pos);
        main.tokens(prompt + pos, count, pos, pos + count == n_prompt ? 1 : 0, "Target prefill");
        commit(pos, count);
    }

    Tokens emitted;
    emitted.reserve(limit);
    qwen_dflash_result result{};
    std::vector<int32_t> proposed(depth), accepted(depth), rolled(depth), batches(depth + 1);
    Clock::time_point first, last;
    auto emit = [&](llama_token id) {
        if (llama_vocab_is_eog(vocab, id)) return false;
        last = Clock::now();
        if (emitted.empty()) first = last;
        emitted.push_back(id);
        return int(emitted.size()) < limit;
    };

    int pos = n_prompt;
    llama_token x = sample(-1);
    while (emit(x)) {
        auto begin = Clock::now();
        const int remaining = limit - int(emitted.size());
        const int wanted = std::min(depth, remaining - 1);
        Tokens guesses;
        if (wanted > 0) {
            Tokens block(1 + wanted, d.mask);
            block[0] = x;
            noise.tokens(block.data(), int(block.size()), pos, 0, "DFlash2 noise block");
            guesses = select(d, llama_get_embeddings_nextn(draft), wanted, vocab);
            // The noise block is speculative. Only verified target features
            // are ever retained in the draft's KV cache.
            require(llama_memory_seq_rm(llama_get_memory(draft), 0, pos, -1), "Draft block rollback failed");
        }
        const int count = int(guesses.size());
        for (int i = 0; i < count; ++i) ++proposed[i];
        result.draftCalls += count;
        ++result.targetCalls;
        ++batches[count];
        result.draftSeconds += since(begin);

        begin = Clock::now();
        Tokens verify{x};
        verify.insert(verify.end(), guesses.begin(), guesses.end());
        {
#ifdef QWEN_DFLASH_PAIR
            VerificationScope scope;
#endif
            main.tokens(verify.data(), count + 1, pos, count + 1, "Target verification");
        }
        int keep = 0;
        bool stop = false;
        for (;;) {
            const auto next = sample(keep - count - 1);
            if (keep == count || next != guesses[keep]) {
                x = next;
                break;
            }
            ++accepted[keep++];
            ++result.accepted;
            if (!emit(next)) {
                stop = true;
                break;
            }
        }
        if (keep < count) {
            require(llama_memory_seq_rm(llama_get_memory(target), 0, pos + keep + 1, -1),
                    "Target could not roll back the rejected tail");
            ++rolled[count - keep - 1];
        }
        result.verifySeconds += since(begin);
        if (stop || llama_vocab_is_eog(vocab, x)) break;

        // Injection is draft work. Skip it when the next token will end
        // generation or only a plain, no-proposal target step remains.
        if (limit - int(emitted.size()) > 2) {
            begin = Clock::now();
            commit(pos, keep + 1);
            result.draftSeconds += since(begin);
        }
        pos += keep + 1;
    }

    require(!emitted.empty(), "Target produced no output tokens");
    result.tokenCount = int32_t(emitted.size());
    result.depth = depth;
    result.tokens = emitted.data();
    result.proposedByDepth = proposed.data();
    result.acceptedByDepth = accepted.data();
    result.rollbacks = rolled.data();
    result.verifiedBatches = batches.data();
    result.firstTokenSeconds = std::chrono::duration<double>(first - start).count();
    result.decodeSeconds = std::chrono::duration<double>(last - first).count();
    result.totalSeconds = since(start);
    on_result(user, &result);
}
} // namespace

extern "C" const char * qwen_dflash_error() { return error_message; }
extern "C" void qwen_dflash_free(qwen_dflash * handle) { delete handle; }

extern "C" qwen_dflash * qwen_dflash_load(const char * path) {
    error_message[0] = 0;
    try {
        require(path && path[0], "Missing DFlash2 model path");
        auto p = llama_model_default_params();
        p.n_gpu_layers = 0;
        p.use_extra_bufts = true;
        p.load_mode = LLAMA_LOAD_MODE_MMAP;
        p.load_mtp = false;
        auto d = std::make_unique<qwen_dflash>();
        d->model.reset(llama_model_load_from_file(path, p));
        auto * model = d->model.get();
        require(model != nullptr, "DFlash2 model loading failed");
        require(llama_model_dflash_variant(model) == LLAMA_DFLASH_VARIANT_DFLASH2,
                "Expected a DFlash2 model with a selector");
        const auto * ids = llama_model_target_layer_ids(model);
        const auto count = llama_model_target_layer_ids_n(model);
        require(ids && count, "DFlash2 target layers missing");
        d->layers.assign(ids, ids + count);
        d->width = llama_model_n_embd(model);
        d->top_k = llama_model_dflash_selector_top_k(model);
        d->block = std::stoi(metadata(model, "dflash.block_size", "0"));
        require(d->block > 1 && d->top_k > 0 && int64_t(d->top_k) * (1LL + d->top_k) <= d->width,
                "Invalid block size or selector dimensions");
        const auto * vocab = llama_model_get_vocab(model);
        require(vocab != nullptr, "Missing draft vocabulary");
        d->vocab = llama_vocab_n_tokens(vocab);
        d->mask = llama_vocab_mask(vocab);
        require(d->mask >= 0 && d->mask < d->vocab, "Missing or invalid DFlash2 mask token");
        const auto tap = metadata(model, "dflash.target_feature_tap", "layer_input");
        require(tap == "attn_input" || tap == "layer_input", "Unknown DFlash2 target feature tap");
        d->attention_input = tap == "attn_input";
        d->causal = metadata(model, "dflash.attention.causal", "false") == "true";
        return d.release();
    } catch (const std::exception & e) {
        std::snprintf(error_message, sizeof(error_message), "%s", e.what());
    } catch (...) {
        std::snprintf(error_message, sizeof(error_message), "Unknown DFlash2 load error");
    }
    return nullptr;
}

extern "C" int32_t qwen_dflash_run(qwen_dflash * handle, llama_context * target, const int32_t * prompt,
        int32_t n_prompt, int32_t limit, int32_t depth, int32_t threads, void * user, qwen_dflash_callback on_result) {
    return qwen_dflash_run_with_pool(handle, target, prompt, n_prompt, limit, depth, threads, nullptr, user, on_result);
}

extern "C" int32_t qwen_dflash_run_with_pool(qwen_dflash * handle, llama_context * target, const int32_t * prompt,
        int32_t n_prompt, int32_t limit, int32_t depth, int32_t threads, ggml_threadpool * pool, void * user,
        qwen_dflash_callback on_result) {
    error_message[0] = 0;
    try {
        require(handle != nullptr, "Missing DFlash2 model handle");
        execute(*handle, target, prompt, n_prompt, limit, depth, threads, pool, user, on_result);
        return 0;
    } catch (const std::exception & e) {
        std::snprintf(error_message, sizeof(error_message), "%s", e.what());
    } catch (...) {
        std::snprintf(error_message, sizeof(error_message), "Unknown DFlash2 run error");
    }
    return 1;
}
