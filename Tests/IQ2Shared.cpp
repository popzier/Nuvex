#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu/quants.h"
#include "IQ2Shared.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

// Both same-pointer and distinct activations are possible for repeated routes.
template <typename X> static int check(const char *label, int nb) {
    constexpr bool xs = std::is_same_v<X, block_iq2_xs>;
    auto upstream = xs ? ggml_vec_dot_iq2_xs_q8_K : ggml_vec_dot_iq2_xxs_q8_K;
    auto rows = xs ? qwen_iq2_xs_rows : qwen_iq2_rows;
    auto pair = xs ? qwen_iq2_xs_shared : qwen_iq2_xxs_shared;
    std::mt19937 rng(298123);
    const int h = nb == 8 ? 64 : 256;
    int checks = 0;
    for (int nr : {0, 1, 2, 3, 4, 5, 6, 7, 8, h - 1, h, h + 1}) {
        if (nb == 3 && nr != 7)
            continue;
        std::vector<X> x(nr * nb);
        std::vector<block_q8_K> y(2 * nb);
        constexpr float guard = -723.5f;
        std::vector<float> d0(nr + 2), d1(nr + 2), d2(nr + 2);
        for (int trial = 0; trial < 8; trial++) {
            const auto *a = y.data();
            const auto *b = a + (trial == 6 ? 0 : nb);
            for (auto &w : x) {
                for (auto &q : w.qs) q = trial < 4 ? (trial & 1 ? 65535 : 0) : rng();
                if constexpr (xs) {
                    for (auto &s : w.scales) s = trial < 4 ? 255 : rng();
                } else if (trial == 2 || trial == 3) {
                    // Grid 57 has maximum magnitude sum. Perturbing q8[1] by
                    // one makes the doubled dot odd above the FP32 exact range.
                    for (int j = 0; j < 8; ++j) {
                        w.qs[4 * j] = w.qs[4 * j + 1] = 0x3939;
                        w.qs[4 * j + 2] = 0;
                        w.qs[4 * j + 3] = 0xf000;
                    }
                }
                w.d = (rng() & 0x8000u) | (rng() % 0x7c00u);
            }
            for (auto &v : y) {
                v.d = (float)int32_t(rng()) * 0x1p-31f;
                for (auto &q : v.qs) q = trial < 4 ? (trial & 1 ? 127 : -128) : int8_t(rng());
                if (trial == 2 || trial == 3)
                    v.qs[1] += trial == 2 ? 1 : -1;
            }
            for (auto *dest : {&d0, &d1, &d2}) std::fill(dest->begin(), dest->end(), guard);
            pair(nb, nr, d0.data() + 1, d1.data() + 1, x.data(), a, b);
            rows(nb, nr, d2.data() + 1, x.data(), a);
            for (auto *dest : {&d0, &d1, &d2}) {
                if (dest->front() != guard || dest->back() != guard) {
                    std::fprintf(stderr, "%s nb=%d nr=%d trial=%d out of bounds\n", label, nb, nr, trial);
                    return 1;
                }
            }
            for (int r = 0; r < nr; r++) {
                const auto *w = x.data() + r * nb;
                for (int k : {0, 1}) {
                    const auto *act = k == 0 ? a : b;
                    float ref;
                    upstream(nb * QK_K, &ref, 0, w, 0, act, 0, 1);
                    const float paired = k == 0 ? d0[r + 1] : d1[r + 1];
                    float prior;
                    if constexpr (xs)
                        prior = qwen_iq2_xs_dot(nb, w, act);
                    else
                        prior = qwen_iq2_xxs_dot(nb, w, act);
                    if (std::memcmp(&paired, &ref, sizeof ref) || std::memcmp(&prior, &ref, sizeof ref) ||
                        (k == 0 && std::memcmp(&d2[r + 1], &ref, sizeof ref))) {
                        std::fprintf(stderr,
                                     "%s nb=%d nr=%d trial=%d row=%d input=%d expected=%a shared=%a prior=%a\n",
                                     label, nb, nr, trial, r, k, ref, paired, prior);
                        return 1;
                    }
                    ++checks;
                }
            }
        }
    }
    std::printf("%s nb=%d: %d outputs matched b13721 and prior dots bitwise.\n", label, nb, checks);
    return 0;
}

int main() {
    for (int i = 0; i < 128; ++i) {
        if (qwen_iq2_pm[i] != (ksigns64[i] | 0x0101010101010101ULL)) {
            std::fprintf(stderr, "Incorrect IQ2 signs for mask %d\n", i);
            return 1;
        }
    }
    return check<block_iq2_xxs>("IQ2_XXS", 2) || check<block_iq2_xxs>("IQ2_XXS", 8) ||
           check<block_iq2_xs>("IQ2_XS", 2) || check<block_iq2_xs>("IQ2_XS", 3) ||
           check<block_iq2_xxs>("IQ2_XXS", 3);
}
