// Link to the original arch/arm/quants.c, using -Wl,-dead_strip on macOS.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu/quants.h"
#include "ExpertDot.h"
#include "IQ1S.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

static __attribute__((noinline)) float candidate(int blocks, const block_iq1_s *x, const block_q8_K *y) {
    return qwen_iq1_s_dot(blocks, x, y);
}

static __attribute__((noinline)) float previous(int blocks, const block_iq1_s *x, const block_q8_K *y) {
    float sum = 0;
    for (int i = 0; i < blocks; ++i) {
        float16_t scale;
        memcpy(&scale, &x[i].d, sizeof scale);
        sum += y[i].d * (float)scale * qwen_iq1_s_block(&x[i], &y[i]);
    }
    return sum;
}

static float reference(int blocks, const block_iq1_s *x, const block_q8_K *y) {
    float value;
    ggml_vec_dot_iq1_s_q8_K(blocks * QK_K, &value, 0, x, 0, y, 0, 1);
    return value;
}

template <typename F>
static double elapsed(F fn, int blocks, const std::vector<block_iq1_s> &x, const block_q8_K *y) {
    const auto start = std::chrono::steady_clock::now();
    for (int k = 0; k < 8; ++k) {
        for (size_t i = 0; i < x.size(); i += blocks) {
            const float value = fn(blocks, &x[i], y);
            asm volatile("" :: "w"(value) : "memory");
        }
    }
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / (8*x.size());
}

int main() {
    std::mt19937 rng(8973);
    size_t checks = 0;
    for (int blocks : {1, 2, 4, 8, 16, 32}) {
        std::vector<block_iq1_s> x(8192);
        std::vector<block_q8_K> y(blocks);
        for (int trial = 0; trial < 8; ++trial) {
            for (auto &w : x) {
                for (auto &q : w.qs) q = trial < 4 ? (trial & 1 ? 255 : 0) : rng();
                const uint16_t flags = 0x7000 | (trial & 1 ? 4095 : 0) | (trial & 2 ? 0x8000 : 0);
                for (auto &h : w.qh) h = trial < 4 ? flags : rng();
                w.d = (rng() & 0x8000u) | (rng() % 0x7c00u);
            }
            for (auto &v : y) {
                v.d = (float)int32_t(rng()) * 0x1p-31f;
                memset(v.bsums, 0, sizeof v.bsums);
                for (int i = 0; i < QK_K; ++i) {
                    v.qs[i] = trial < 4 ? (trial & 2 ? 127 : -128) : int8_t(rng());
                    v.bsums[i/16] += v.qs[i];
                }
            }
            for (size_t i = 0; i < x.size(); i += blocks) {
                const float ref = reference(blocks, &x[i], y.data());
                const float old = previous(blocks, &x[i], y.data());
                const float got = candidate(blocks, &x[i], y.data());
                if (memcmp(&ref, &got, sizeof ref) || memcmp(&ref, &old, sizeof ref)) {
                    std::fprintf(stderr, "Mismatch blocks=%d trial=%d row=%zu: upstream %a previous %a candidate %a\n", blocks, trial, i/blocks, ref, old, got);
                    return 1;
                }
                ++checks;
            }
        }
        if (blocks < 4 || blocks > 16) continue;
        double base[7], fast[7];
        for (int j = 0; j < 7; ++j) {
            if (j & 1) {
                base[j] = elapsed(previous, blocks, x, y.data());
                fast[j] = elapsed(candidate, blocks, x, y.data());
            } else {
                fast[j] = elapsed(candidate, blocks, x, y.data());
                base[j] = elapsed(previous, blocks, x, y.data());
            }
        }
        std::sort(base, base + 7);
        std::sort(fast, fast + 7);
        std::printf("IQ1_S n=%d median ns/block: previous %.2f candidate %.2f (%.3fx)\n",
                    blocks * QK_K, base[3], fast[3], base[3] / fast[3]);
    }
    std::printf("IQ1_S: %zu rows matched b13721 bitwise\n", checks);
}
