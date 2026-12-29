// Link to the original arch/arm/quants.c, using -Wl,-dead_strip on macOS.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu/quants.h"
#include "ExpertDot.h"
#include "IQ2.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <type_traits>
#include <vector>

static int8_t signs[1024];

static __attribute__((noinline)) float candidate(int nb, const block_iq2_xs *x, const block_q8_K *y) {
    return qwen_iq2_xs_dot(nb, x, y);
}

static __attribute__((noinline)) float candidate(int nb, const block_iq2_xxs *x, const block_q8_K *y) {
    return qwen_iq2_xxs_dot(nb, x, y);
}

static float reference(int nb, const block_iq2_xs *x, const block_q8_K *y) {
    float result;
    ggml_vec_dot_iq2_xs_q8_K(nb * QK_K, &result, 0, x, 0, y, 0, 1);
    return result;
}

static float reference(int nb, const block_iq2_xxs *x, const block_q8_K *y) {
    float result;
    ggml_vec_dot_iq2_xxs_q8_K(nb * QK_K, &result, 0, x, 0, y, 0, 1);
    return result;
}

static float previous(int nb, const block_iq2_xs *x, const block_q8_K *y) {
    return reference(nb, x, y);
}

static __attribute__((noinline)) float previous(int nb, const block_iq2_xxs *x, const block_q8_K *y) {
    float sum = 0;
    for (int i = 0; i < nb; ++i) {
        float16_t scale;
        memcpy(&scale, &x[i].d, sizeof scale);
        sum += (float)scale * y[i].d * qwen_iq2_xxs_block(&x[i], &y[i], signs);
    }
    return 0.25f * sum;
}

template<bool fast, typename T>
static double elapsed(int blocks, const std::vector<T> &x, const block_q8_K *y) {
    const auto start = std::chrono::steady_clock::now();
    for (int k = 0; k < 5; ++k) {
        for (size_t i = 0; i < x.size(); i += blocks) {
            const float value = fast ? candidate(blocks, &x[i], y) : previous(blocks, &x[i], y);
            asm volatile("" :: "w"(value) : "memory");
        }
    }
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / (5 * x.size());
}

template<typename T>
static int bench(const char *name) {
    std::mt19937 rng(8934);
    size_t checks = 0;
    for (int blocks : {1, 2, 4, 8, 16, 32}) {
        std::vector<T> x(8192);
        std::vector<block_q8_K> y(blocks);
        for (int trial = 0; trial < 7; ++trial) {
            for (auto &w : x) {
                for (auto &q : w.qs) q = trial < 4 ? (trial & 1 ? 65535 : 0) : rng();
                if constexpr (std::is_same_v<T, block_iq2_xs>) {
                    for (auto &s : w.scales) s = trial < 4 ? 255 : rng();
                } else if (trial == 2 || trial == 3) {
                    // Entry 57 (0x39) reaches the maximum grid sum, with
                    // positive signs and the largest possible scale nibble.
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
            }
            // Perturb an extreme case to exercise inexact rounding above 2^24.
            if (trial == 2 || trial == 3) {
                for (auto &v : y) v.qs[1] += trial == 2 ? 1 : -1;
            }
            for (size_t i = 0; i < x.size(); i += blocks) {
                const float ref = reference(blocks, &x[i], y.data());
                const float old = previous(blocks, &x[i], y.data());
                const float got = candidate(blocks, &x[i], y.data());
                if (memcmp(&ref, &got, sizeof ref) || memcmp(&ref, &old, sizeof ref)) {
                    std::fprintf(stderr, "%s mismatch blocks=%d trial=%d row=%zu: upstream %a previous %a candidate %a\n",
                                 name, blocks, trial, i / blocks, ref, old, got);
                    return 1;
                }
                ++checks;
            }
        }
        if (blocks != 2 && blocks != 8) continue;
        double base[7], fast[7];
        for (int j = 0; j < 7; ++j) {
            if (j & 1) {
                base[j] = elapsed<false>(blocks, x, y.data());
                fast[j] = elapsed<true>(blocks, x, y.data());
            } else {
                fast[j] = elapsed<true>(blocks, x, y.data());
                base[j] = elapsed<false>(blocks, x, y.data());
            }
        }
        std::sort(base, base + 7);
        std::sort(fast, fast + 7);
        std::printf("%s n=%d median ns/block: previous %.2f candidate %.2f (%.3fx)\n",
                    name, blocks * QK_K, base[3], fast[3], base[3] / fast[3]);
    }
    std::printf("%s: %zu rows matched b13721 bitwise\n", name, checks);
    return 0;
}

int main() {
    // Check the bound used to defer the XXS even/odd rounding to one conversion.
    for (uint64_t grid : iq2xxs_grid) {
        int total = 0;
        for (int j = 0; j < 8; ++j) total += uint8_t(grid >> (8 * j));
        if (total > 203) {
            std::fprintf(stderr, "IQ2_XXS grid exceeds the b13721 magnitude bound\n");
            return 1;
        }
    }
    for (int i = 0; i < 1024; ++i) signs[i] = (ksigns_iq2xs[i / 8] >> (i % 8)) & 1 ? -1 : 1;
    return bench<block_iq2_xs>("IQ2_XS") || bench<block_iq2_xxs>("IQ2_XXS");
}
