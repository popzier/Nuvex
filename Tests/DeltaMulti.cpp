// Single-head verification against b13721 ops.cpp's GDN update order.
// Link the actual ggml F32 vector routines, without a model or a graph.
#include "DeltaMulti.h"
#include "vec.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using Values = std::vector<float>;
constexpr int D = 128, H = 32, stride = D*H;
struct Input {
    float k[D], v[D], q[D], decay, beta;
};
using Steps = std::vector<qwen_delta_token>;
static int runs;
static size_t checked;
static float dot(const float * x, const float * y) {
    float v;
    ggml_vec_dot_f32(D, &v, 0, x, 0, y, 0, 1);
    return v;
}

static void advance(Values & state, const qwen_delta_token & t, float * scores) {
    ggml_vec_scale_f32(D*D, state.data(), t.decay);
    float delta[D];
    for (int j = 0; j < D; ++j)
        delta[j] = (t.v[j] - dot(&state[j*D], t.k)) * t.beta;
    for (int j = 0; j < D; ++j)
        ggml_vec_mad_f32(D, &state[j*D], t.k, delta[j]);
    if (scores) {
        for (int j = 0; j < D; ++j)
            scores[j] = dot(&state[j*D], t.q) * (1.0f / sqrtf(float(D)));
    }
}

static void compare(const Values & expected, const Values & actual, const char * which) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(expected[i]) || std::memcmp(&expected[i], &actual[i], sizeof(float))) {
            std::fprintf(stderr, "case %d %s[%zu] expected=%a got=%a\n", runs, which, i, expected[i], actual[i]);
            std::exit(1);
        }
    }
    checked += expected.size();
}

static void verify(Values & state, const std::vector<Input> & pending, int replay, const std::vector<Input> & added) {
    const int n = int(added.size()), offset = ((runs / 2) % H) * D;
    constexpr float poison = -0x1.423p113f;
    Steps steps;
    for (int j = 0; j < replay; ++j) {
        const auto & t = pending.at(j);
        steps.push_back({t.k, t.v, nullptr, t.decay, t.beta});
    }
    for (const auto & t : added) steps.push_back({t.k, t.v, t.q, t.decay, t.beta});
    Values expected = state;
    for (int j = 0; j < replay; ++j) advance(expected, steps[j], nullptr);
    Values ref_final = expected, ref_scores(n*stride, poison);
    for (int j = 0; j < n; ++j) advance(ref_final, steps[replay+j], &ref_scores[offset+j*stride]);
    for (bool store : {true, false}) {
        ++runs;
        Values actual = state, scratch(D*D, poison), scores(n*stride, poison);
        qwen_delta_multi(actual.data(), store ? scratch.data() : nullptr,
                         &scores[offset], steps.data(), replay, n);
        compare(expected, actual, "committed");
        compare(ref_scores, scores, "scores and guards");
        if (store) compare(ref_final, scratch, "speculative");
        else state = actual; // The next call continues from this committed cache.
    }
}
} // namespace

int main() {
#ifdef QWEN_WIDE
    constexpr int max_tokens = 8;
#else
    constexpr int max_tokens = 4;
#endif
    std::mt19937 rng(3517);
    auto value = [&] { return (int(rng() % 131071) - 65535) * 0x1p-19f; };
    auto tokens = [&](int n, bool stress) {
        std::vector<Input> result(n);
        for (auto & t : result) {
            for (int i = 0; i < D; ++i) {
                t.k[i] = value();
                t.q[i] = value();
                t.v[i] = value() * (stress ? 0x1p50f : 1.f);
            }
            t.beta = stress ? float(rng()%2) : 0.5f + value();
            t.decay = stress ? float(rng()%2) : std::exp(value() - 0.25f);
        }
        return result;
    };
    for (bool stress : {false, true}) {
        Values state(D*D);
        for (auto & x : state) x = value() * (stress ? 0x1p70f : 1.f);
        for (int n = 2; n <= max_tokens; ++n) {
            for (int replay = 0; replay <= 8; ++replay) {
                auto initial = state;
                verify(initial, tokens(8, stress), replay, tokens(n, stress));
            }
        }
        // Reuse the last batch's accepted prefix across mixed-length verifications.
        std::vector<Input> pending;
        for (int j = 0; j < 64; ++j) {
            auto added = tokens(2 + int(rng() % (max_tokens-1)), stress);
            verify(state, pending, int(rng() % (pending.size() + 1)), added);
            pending = added;
        }
    }
    std::printf("PASS DeltaMulti b13721 vec: %d checks, %zu float values bitwise identical\n", runs, checked);
}
