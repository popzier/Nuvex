#include "QwenSim.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;

static llama_sampler * sampler(int vocab, int steps, bool reference, unsigned seed, float temp) {
    llama_sampler * s = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (reference) llama_sampler_chain_add(s, llama_sampler_init_penalties(vocab, steps, 1, 0, 1.5f));
    llama_sampler_chain_add(s, llama_sampler_init_top_k(20));
    llama_sampler_chain_add(s, llama_sampler_init_top_p(0.8f, 1));
    llama_sampler_chain_add(s, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(s, llama_sampler_init_dist(seed));
    return s;
}

static bool check_draft() {
    constexpr int vocab = 248320;
    constexpr uint64_t tail = 1ULL << 60;
    std::vector<float> scores(vocab, -1.f);
    qwen_sim_history cold = {}, warm = {};
    for (int i = 0; i < 60; ++i) scores[(i+1)*4096-1] = float(i);
    const auto original = scores;
    const uint64_t high = tail | (1ULL<<59) | (1ULL<<58);
    const uint64_t low = tail | 3;
    for (int i = 0; i < 20; ++i)
        if (qwen_sim_track(&warm, scores.data(), vocab, 2) != high) return false;
    if (scores != original) return false;
    std::fill(scores.begin(), scores.end(), 1.f);
    if (qwen_sim_track(&cold, scores.data(), vocab, 2) != low ||
        qwen_sim_track(&warm, scores.data(), vocab, 2) != high) return false;
    for (int i = 0; i < 64; ++i) qwen_sim_track(&warm, scores.data(), vocab, 2);
    if (qwen_sim_track(&warm, scores.data(), vocab, 2) != low) return false;
    if (qwen_sim_track(&cold, scores.data(), vocab-1, 24) ||
        qwen_sim_track(&cold, scores.data(), vocab, 60) ||
        qwen_sim_track(&cold, scores.data(), vocab, 0) ||
        qwen_sim_track(&cold, nullptr, vocab, 24)) return false;
    scores[4096] = std::numeric_limits<float>::infinity();
    return qwen_sim_track(&cold, scores.data(), vocab, 24) == 0;
}

int main() {
    if (!check_draft()) return 1;
    std::puts("Draft bands: selection, ties, isolation, decay and fallback passed.");
    std::mt19937 rng(42);
    int checked = 0;
    double normal = 0, optimized = 0;
    for (int n : {1, 3, 19, 20, 21, 63, 1025, 5119, 5120, 5121, 9137, 248320}) {
        const int steps = n == 248320 ? 128 : 24;
        std::vector<float> logits(n), original(n);
        std::vector<llama_token_data> full(n);
        for (unsigned seed : {7, 149, 8452}) {
            const float temp = seed == 7 ? 0.7f : (seed == 149 ? 0.1f : 1.3f);
            auto * old = sampler(n, steps, true, seed, temp);
            auto * fast = sampler(n, steps, false, seed, temp);
            auto * state = qwen_sim_create(n);
            for (int t=0; t<steps; ++t) {
                for (int i=0; i<n; ++i) {
                    float score = float(int32_t(rng())) / 2.0e8f;
                    if (t % 8 == 1) score = 1;
                    if (t % 8 == 2) score = int(score * 0.6f);
                    if (t % 8 == 3 && i%2 == 0 && n>1) score = -std::numeric_limits<float>::infinity();
                    if (t % 8 == 4) score = float(i);
                    if (t % 8 == 5) score = -float(i);
                    if (t % 8 == 6 && i == n-1) score = 100;
                    logits[i] = score;
                }
                original = logits;
                if (qwen_sim_greedy(logits.data(),n) != std::max_element(logits.begin(),logits.end())-logits.begin()) {
                    fprintf(stderr, "greedy mismatch n=%d step=%d\n", n, t);
                    return 1;
                }
                auto t0 = Clock::now();
                for (int i=0; i<n; ++i) full[i] = {i, logits[i], 0};
                llama_token_data_array ref{full.data(), full.size(), -1, false};
                llama_sampler_apply(old, &ref);
                llama_token token = ref.data[ref.selected].id;
                llama_sampler_accept(old, token);
                auto t1 = Clock::now();
                const llama_token candidate = qwen_sim_sample(state, fast, logits.data());
                auto t2 = Clock::now();
                if (token != candidate || memcmp(logits.data(), original.data(), n * sizeof(float))) {
                    fprintf(stderr, "stochastic mismatch n=%d step=%d seed=%u ref=%d got=%d\n", n, t, seed, token, candidate);
                    return 1;
                }
                checked++;
                if (n == 248320) {
                    normal += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    optimized += std::chrono::duration<double, std::milli>(t2 - t1).count();
                }
            }
            qwen_sim_free(state);
            llama_sampler_free(fast);
            llama_sampler_free(old);
        }
    }
    printf("Matched %d greedy and %d stochastic decisions. 384 full vocabulary rows, %.2f vs %.2f ms total.\n",
           checked, checked, normal, optimized);
}
