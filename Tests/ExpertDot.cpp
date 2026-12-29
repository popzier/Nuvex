// clang++ -O3 -std=c++17 -march=armv8.2-a+dotprod+fp16 -I .build/llama.cpp-b13721/ggml/src Tests/ExpertDot.cpp -o /tmp/expert-dot
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "../Scripts/Native/ExpertDot.h"
#include "../Scripts/Native/IQ2Rows.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

// Decode each weight independently. The outer block scales belong to quants.c.
static float iq1_reference(const block_iq1_s & x, const block_q8_K & y) {
    int total = 0;
    for (int i = 0; i < QK_K; ++i) {
        const unsigned h = x.qh[i / 32];
        const unsigned hi = (h >> (3 * ((i / 8) % 4))) & 7;
        const auto grid = iq1s_grid[x.qs[i / 8] + 256 * hi];
        const int q = int8_t(grid >> (8 * (i % 8)));
        const int odd = 2 * ((h >> 12) & 7) + 1;
        total += (8 * q + (h & 0x8000 ? -1 : 1)) * odd * y.qs[i];
    }
    return total * IQ1S_DELTA;
}

static float iq2_reference(const block_iq2_xxs & x, const block_q8_K & y) {
    const auto bytes = reinterpret_cast<const uint8_t *>(x.qs);
    float sums[2] = {};
    for (int g = 0; g < QK_K / 32; ++g) {
        const auto p = bytes + 8 * g;
        uint32_t h;
        memcpy(&h, p + 4, 4);
        int dot = 0;
        for (int i = 0; i < 32; ++i) {
            const auto grid = iq2xxs_grid[p[i / 8]];
            const int q = uint8_t(grid >> (8 * (i % 8)));
            const unsigned signs = ksigns_iq2xs[(h >> (7 * (i / 8))) & 127];
            dot += (signs & (1 << (i % 8)) ? -q : q) * y.qs[32 * g + i];
        }
        sums[g % 2] += dot * (0.5f + (h >> 28));
    }
    return sums[0] + sums[1];
}

// One activation vector serves several contiguous expert weight rows.
// Include both production tile heights, partial groups and a scalar fallback.
static int check_iq2_rows() {
    std::mt19937 rng(5418);
    constexpr float sentinel = -1234.5f;
    int checked = 0;
    for (int nb : {2, 8, 3}) {
        for (int nr : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 63, 64, 65, 255, 256, 257}) {
            if (nb == 3 && nr != 7) continue;
            std::vector<block_iq2_xxs> x(nr * nb);
            std::vector<block_q8_K> y(nb);
            std::vector<float> dst(nr + 2);
            for (int trial = 0; trial < 7; ++trial) {
                for (auto &w : x) {
                    for (auto &q : w.qs) q = trial < 2 ? (trial ? 65535 : 0) : rng();
                    if (trial == 2 || trial == 3) {
                        // Grid 57 maximizes the sum of magnitudes at 203.
                        for (int i = 0; i < 32; i += 4) {
                            w.qs[i] = w.qs[i+1] = 0x3939;
                            w.qs[i+2] = 0;
                            w.qs[i+3] = 0xf000;
                        }
                    }
                    w.d = (rng() & 0x8000u) | (rng() % 0x7c00u);
                }
                for (auto &v : y) {
                    v.d = float(int32_t(rng())) * 0x1p-31f;
                    for (auto &q : v.qs) q = trial < 4 ? (trial & 1 ? 127 : -128) : int8_t(rng());
                    // Make the doubled sum odd above 2^24 to exercise rounding.
                    if (trial == 2 || trial == 3) v.qs[1] += trial == 2 ? 1 : -1;
                }
                std::fill(dst.begin(), dst.end(), sentinel);
                qwen_iq2_rows(nb, nr, dst.data() + 1, x.data(), y.data());
                if (dst.front() != sentinel || dst.back() != sentinel) {
                    std::fprintf(stderr, "IQ2_XXS wrote past the output nb=%d nr=%d trial=%d\n", nb, nr, trial);
                    return 1;
                }
                for (int r = 0; r < nr; ++r) {
                    const auto *w = x.data() + r * nb;
                    float sum = 0;
                    for (int i = 0; i < nb; ++i) {
                        float16_t scale;
                        std::memcpy(&scale, &w[i].d, sizeof scale);
                        sum += float(scale) * y[i].d * iq2_reference(w[i], y[i]);
                    }
                    const float ref = sum * 0.25f, single = qwen_iq2_xxs_dot(nb, w, y.data());
                    if (std::memcmp(&ref, &single, sizeof ref) || std::memcmp(&ref, &dst[r+1], sizeof ref)) {
                        std::fprintf(stderr, "IQ2_XXS nb=%d nr=%d trial=%d row=%d scalar=%a single=%a rows=%a\n",
                                     nb, nr, trial, r, ref, single, dst[r+1]);
                        return 1;
                    }
                    ++checked;
                }
            }
        }
    }
    std::printf("IQ2_XXS: %d rows matched scalar and single-row dots bitwise\n", checked);
    return 0;
}

int main() {
    if (check_iq2_rows()) return 1;
    int8_t signs[1024];
    for (int i = 0; i < 1024; ++i) {
        signs[i] = ksigns_iq2xs[i / 8] & (1 << (i % 8)) ? -1 : 1;
    }
    std::mt19937 rng(93873);
    constexpr int count = 20032;
    for (int k = 0; k < count; ++k) {
        block_iq1_s a = {};
        block_iq2_xxs b = {};
        block_q8_K y = {};
        for (auto & q : a.qs) q = k < 32 ? (k & 4 ? 255 : 0) : rng();
        for (auto & h : a.qh) h = k < 32 ? (k & 8 ? 0xf000 : 0x7000) | (k & 4 ? 4095 : 0) : rng();
        for (auto & q : b.qs) q = k < 32 ? (k & 16 ? 65535 : 0) : rng();
        for (int i = 0; i < QK_K; ++i) {
            const int edge[] = {-128, 127, 0, i % 2 ? -128 : 127};
            y.qs[i] = k < 32 ? edge[k % 4] : int8_t(rng());
            y.bsums[i / 16] += y.qs[i];
        }
        const float ref1 = iq1_reference(a, y), ref2 = iq2_reference(b, y);
        const float got1 = qwen_iq1_s_block(&a, &y), got2 = qwen_iq2_xxs_block(&b, &y, signs);
        if (memcmp(&ref1, &got1, sizeof(float)) || memcmp(&ref2, &got2, sizeof(float))) {
            std::fprintf(stderr, "case %d: IQ1_S %.9g vs %.9g, IQ2_XXS %.9g vs %.9g\n",
                         k, got1, ref1, got2, ref2);
            return 1;
        }
    }
    std::printf("IQ1_S and IQ2_XXS passed %d blocks each (bitwise)\n", count);
}
