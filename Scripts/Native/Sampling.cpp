#include "QwenSim.h"
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// Only used for Qwen4 replies in the arm64 iOS simulator. The presence
// window is the entire reply. Prompt and prior turns are never penalized.
struct qwen_sim_state {
    std::vector<float> adjusted;
    std::vector<llama_token_data> candidates;
    std::vector<llama_token> seen;
    explicit qwen_sim_state(int32_t n) : adjusted(n) {
        candidates.reserve(std::min(n, 16384));
    }
};

qwen_sim_state * qwen_sim_create(int32_t vocab) {
    if (vocab <= 0) return nullptr;
    return new qwen_sim_state(vocab);
}

void qwen_sim_free(qwen_sim_state * state) { delete state; }

static inline float highest(const float * p, int n) {
    float32x4_t a = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t b = a, c = a, d = a;
    int i = 0;
    for (; i <= n - 16; i += 16) {
        a = vmaxnmq_f32(a, vld1q_f32(p + i));
        b = vmaxnmq_f32(b, vld1q_f32(p + i + 4));
        c = vmaxnmq_f32(c, vld1q_f32(p + i + 8));
        d = vmaxnmq_f32(d, vld1q_f32(p + i + 12));
    }
    float result = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(a, b), vmaxnmq_f32(c, d)));
    for (; i < n; ++i) if (p[i] > result) result = p[i];
    return result;
}

llama_token qwen_sim_greedy(const float * p, int32_t n) {
    if (!p || n <= 0) return LLAMA_TOKEN_NULL;
    if (std::isnan(p[0])) return 0;
    const float best = highest(p, n);
    const float32x4_t limit = vdupq_n_f32(best);
    // Keep llama.cpp's strict > tie behavior by returning the first max.
    int i = 0;
    for (; i <= n - 4; i += 4) {
        if (vmaxvq_u32(vceqq_f32(vld1q_f32(p + i), limit))) break;
    }
    for (; i < n; ++i) if (p[i] == best) return i;
    return LLAMA_TOKEN_NULL;
}

llama_token qwen_sim_sample(qwen_sim_state * state, llama_sampler * chain, const float * logits) {
    if (!state || !chain || !logits) return LLAMA_TOKEN_NULL;
    const int n = int(state->adjusted.size());
    const float * scores = logits;
    if (!state->seen.empty()) {
        // Never change llama.cpp's output buffer. Apply the presence penalty
        // exactly once per distinct generated token, before the top-k stage.
        std::copy_n(logits, n, state->adjusted.data());
        for (const auto id : state->seen) state->adjusted[id] -= 1.5f;
        scores = state->adjusted.data();
    }
    constexpr int k = 20, group = 256, prefix = k * group;
    auto & candidates = state->candidates;
    candidates.clear();
    // Leave the prefix intact for std::partial_sort. It contains at least
    // k distinct entries >= floor, one per group. Later entries below floor
    // cannot enter the heap. Retain ties and original ID order.
    float floor = std::numeric_limits<float>::infinity();
    if (n > prefix) {
        for (int i = 0; i < prefix; i += group)
            floor = std::min(floor, highest(scores + i, group));
    }
    int i = 0;
    for (; i < std::min(n, prefix); ++i) candidates.push_back({i, scores[i], 0});
    const float32x4_t bound = vdupq_n_f32(floor);
    for (; i <= n - 4; i += 4) {
        const auto keep = vcgeq_f32(vld1q_f32(scores + i), bound);
        if (!vmaxvq_u32(keep)) continue;
        for (int j = i; j < i+4; ++j)
            if (scores[j] >= floor) candidates.push_back({j, scores[j], 0});
    }
    for (; i < n; ++i)
        if (scores[i] >= floor) candidates.push_back({i, scores[i], 0});
    llama_token_data_array data{candidates.data(), candidates.size(), -1, false};
    llama_sampler_apply(chain, &data);
    if (data.selected < 0 || size_t(data.selected) >= data.size) return LLAMA_TOKEN_NULL;
    const llama_token id = data.data[data.selected].id;
    if (id < 0 || id >= n) return LLAMA_TOKEN_NULL;
    llama_sampler_accept(chain, id);
    if (std::find(state->seen.begin(), state->seen.end(), id) == state->seen.end())
        state->seen.push_back(id);
    return id;
}

// Restrict the hint to one synchronous CPU decode on its calling
// thread. The shared model, worker pool, target logits and KV stay intact.
// A backend dispatched on another thread automatically uses the full head.

static thread_local uint64_t active_mask = 0;

extern "C" uint64_t qwen_sim_active_mask(void) { return active_mask; }

int32_t qwen_sim_draft_decode(llama_context *ctx, llama_batch_ext *batch, uint64_t mask) {
    struct Scope {
        uint64_t saved = active_mask;
        ~Scope() { active_mask = saved; }
    } scope;
    constexpr uint64_t tail = 1ULL << 60;
    if (!ctx || !batch) return -1;
    active_mask = (mask & tail) && (mask & (tail-1)) && (mask >> 61) == 0 ? mask : 0;
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
}

// Rank the peaks in the last verified target row. Exponential decay
// lets the shortlist follow a topic or language change within the reply.
// The final band is reserved for special tokens, including end markers.
uint64_t qwen_sim_track(qwen_sim_history *state, const float *scores, int32_t vocab, int32_t count) {
    if (!state || !scores || vocab != 248320 || count <= 0 || count >= 60) return 0;
    float *history = state->importance;
    float peaks[60];
    int order[60];
    for (int i=0; i<60; ++i) {
        order[i] = i;
        peaks[i] = highest(scores + i * 4096, 4096);
        if (!std::isfinite(peaks[i]) || !std::isfinite(history[i])) return 0;
    }
    std::sort(order, order+60, [&](int i, int j) {
        return peaks[i] != peaks[j] ? peaks[i] > peaks[j] : i < j;
    });
    for (int rank=0;rank<60;++rank) {
        const int i = order[rank];
        history[i] = 0.875f * history[i] + 1.f / sqrtf(1.f+rank);
    }
    std::sort(order, order+60, [&](int i, int j) {
        return history[i] != history[j] ? history[i] > history[j] : i < j;
    });
    uint64_t mask = 1ULL << 60;
    for (int i = 0; i < count; ++i) mask |= 1ULL << order[i];
    return mask;
}
