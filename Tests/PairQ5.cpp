// Build against the original b13721 ggml-cpu/arch/arm/repack.cpp on an I8MM-capable Mac.
// Link with -Wl,-dead_strip to discard unrelated GGML entry points.
#include "repack.h"
#include "PairQ5.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Give both versions a function-call boundary and runtime dimensions.
__attribute__((noinline))
static void candidate(int n, float *dst, size_t stride, const void *vx, const void *vy, int cols) {
    qwen_pair5::multiply(n, dst, stride, vx, vy, cols);
}

template <typename F>
static double measure(F fn, size_t tiles) {
    const size_t repeats = 32768 / tiles;
    const auto start = std::chrono::steady_clock::now();
    for (size_t k = 0; k < repeats; ++k) {
        fn();
        asm volatile("" ::: "memory");
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::nano>(elapsed).count() / repeats / tiles;
}

int main() {
    std::mt19937 rng(7332);
    int checks = 0;
    for (int cols : {8, 16, 40, 256, 2048, 32768}) for (int blocks : {1, 2, 5, 8, 16, 32}) {
        if (cols > 256 && blocks != 8) continue;
        const int n = blocks * QK_K;
        std::vector<block_q5_Kx8> w(blocks * cols / 8);
        std::vector<block_q8_K> a(2*blocks);
        const int stride = cols + 3;
        std::vector<float> old(2*stride + 2, 123.0f), current(2*stride + 2, 123.0f);
        auto reference = [&]() {
            for (int r = 0; r < 2; ++r)
                ggml_gemv_q5_K_8x8_q8_K(n, old.data() + 1 + r*stride, stride,
                                         w.data(), a.data() + r*blocks, 1, cols);
        };
        auto fast = [&]() { candidate(n, current.data() + 1, stride, w.data(), a.data(), cols); };
        for (int trial = 0; trial < (cols > 256 ? 1 : 32); ++trial) {
            const bool edge = cols <= 256 && trial < 16;
            for (auto & block : w) {
                for (auto & q : block.qs) q = edge ? (trial % 4 < 2 ? 255 : 0) : rng();
                const unsigned high = trial < 4 ? 255 : trial < 8 ? 0 : (1u << (trial % 8));
                for (auto & h : block.qh) h = edge ? high : rng();
                for (auto & s : block.scales) s = edge ? 255 : rng();
                for (auto & d : block.d) d = rng() % 0x4200;
                for (auto & d : block.dmin) d = rng() % 0x4200;
            }
            for (auto & block : a) {
                block.d = double(int32_t(rng())) / 2147483648.0;
                if (trial == 16) {
                    block.d = 0;
                    memset(block.qs, 0, sizeof block.qs);
                    continue;  // Leave the previous sub-block sums in place.
                }
                memset(block.bsums, 0, sizeof block.bsums);
                for (int i = 0; i < QK_K; ++i) {
                    block.qs[i] = edge ? (trial % 2 ? 127 : -128) : int8_t(rng());
                    block.bsums[i/16] += block.qs[i];
                }
            }
            reference();
            fast();
            for (size_t j = 0; j < old.size(); ++j) {
                if (memcmp(&old[j], &current[j], sizeof(float))) {
                    std::fprintf(stderr, "Mismatch cols=%d n=%d trial=%d index=%zu: %a vs %a\n",
                                 cols, n, trial, j, old[j], current[j]);
                    return 1;
                }
            }
            checks += 2*cols;
        }
        if (blocks == 8 && cols >= 256) {
            double orig[7], simd[7];
            for (int rep = 0; rep < 7; ++rep) {
                if (rep % 2) {
                    orig[rep] = measure(reference, w.size());
                    simd[rep] = measure(fast, w.size());
                } else {
                    simd[rep] = measure(fast, w.size());
                    orig[rep] = measure(reference, w.size());
                }
            }
            std::sort(orig, orig + 7);
            std::sort(simd, simd + 7);
            std::printf("n=%d cols=%d median ns per 8x256 tile: two GEMVs %.2f, paired I8MM %.2f, %.3fx\n",
                        n, cols, orig[3], simd[3], orig[3] / simd[3]);
        }
    }
    std::printf("%d two-row Q5_K results matched b13721 bitwise\n", checks);
}
