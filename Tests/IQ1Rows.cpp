#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu/quants.h"
#include <algorithm>
#include "IQ1Rows.h"
#include <cstdio>
#include <random>
#include <vector>
#include <type_traits>
#include <cstring>

template <typename Weight, typename Ref, typename Single, typename Rows, typename Shared>
static bool check(const char *label, Ref reference, Single single, Rows rows, Shared shared) {
    std::mt19937 rng(87434);
    int checks = 0;
    for (int nr : {0, 1, 2, 3, 4, 5, 6, 7, 8, 63, 64, 65, 127, 128, 129}) {
        std::vector<Weight> x(nr * 8);
        std::vector<block_q8_K> y(16);
        constexpr float guard = -153.25f;
        std::vector<float> first(nr + 2), second(nr + 2), plain(nr + 2);
        for (int trial = 0; trial < 8; trial++) {
            for (auto &w : x) {
                for (auto &q : w.qs) q = trial < 4 ? (trial & 1 ? 255 : 0) : rng();
                const uint16_t scale = (rng() & 0x8000u) | (rng() % 0x7c00u);
                if constexpr (std::is_same_v<Weight, block_iq1_m>) {
                    for (auto &h : w.qh)
                        h = trial < 4 ? (trial & 1 ? 0x77 : 0) | (trial & 2 ? 0x88 : 0) : rng();
                    for (int j = 0; j < 4; ++j) {
                        const unsigned field = trial < 4 ? 4095 : (rng() & 4095);
                        w.scales[2 * j] = field;
                        w.scales[2 * j + 1] = (field >> 8) | (((scale >> (4 * j)) & 15) << 4);
                    }
                } else {
                    w.d = scale;
                    const uint16_t flags = 0x7000 | (trial & 1 ? 4095 : 0) | (trial & 2 ? 0x8000 : 0);
                    for (auto &h : w.qh) h = trial < 4 ? flags : rng();
                }
            }
            for (auto &v : y) {
                v.d = (float)int32_t(rng()) * 0x1p-31f;
                memset(v.bsums, 0, sizeof v.bsums);
                for (int i = 0; i < 256; i++) {
                    v.qs[i] = trial < 4 ? (trial & 2 ? 127 : -128) : int8_t(rng());
                    v.bsums[i / 16] += v.qs[i];
                }
            }
            const auto *y0 = y.data();
            // A repeated ID in one token can also produce a shared activation.
            const auto *y1 = y0 + (trial == 5 ? 0 : 8);
            for (auto *out : {&first, &second, &plain}) std::fill(out->begin(), out->end(), guard);
            shared(nr, first.data() + 1, second.data() + 1, x.data(), y0, y1);
            rows(nr, plain.data() + 1, x.data(), y0);
            for (auto *out : {&first, &second, &plain}) {
                if (out->front() != guard || out->back() != guard) {
                    std::fprintf(stderr, "%s out of bounds nr=%d trial=%d\n", label, nr, trial);
                    return false;
                }
            }
            for (int i = 0; i < nr; i++) {
                const auto *w = x.data() + 8 * i;
                for (int t : {0, 1}) {
                    const auto *act = t == 0 ? y0 : y1;
                    float ref;
                    reference(2048, &ref, 0, w, 0, act, 0, 1);
                    const float old = single(8, w, act);
                    const float paired = t == 0 ? first[i + 1] : second[i + 1];
                    if (std::memcmp(&ref, &old, sizeof ref) || std::memcmp(&ref, &paired, sizeof ref) ||
                        (t == 0 && std::memcmp(&ref, &plain[i + 1], sizeof ref))) {
                        std::fprintf(stderr,
                                     "%s nr=%d trial=%d row=%d token=%d expected=%a single=%a shared=%a\n",
                                     label, nr, trial, i, t, ref, old, paired);
                        return false;
                    }
                    ++checks;
                }
            }
        }
    }
    std::printf("%s: %d outputs matched b13721 and single-row dots bitwise.\n", label, checks);
    return true;
}
int main() {
    if (!check<block_iq1_s>("IQ1_S", ggml_vec_dot_iq1_s_q8_K, qwen_iq1_s_dot, qwen_iq1_s_rows,
                            qwen_iq1_s_shared))
        return 1;
    if (!check<block_iq1_m>("IQ1_M", ggml_vec_dot_iq1_m_q8_K, qwen_iq1_m_dot, qwen_iq1_m_rows,
                            qwen_iq1_m_shared))
        return 1;
    return 0;
}
