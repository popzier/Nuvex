// Link against the original b13721 arm/repack.cpp with -Wl,-dead_strip.
#include "repack.h"
#include "SingleQ8.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(7332);
    int checks = 0;
    // Include both sides of the 2048 cutoff, four-column tails, and the
    // 32/36-column worker slices of Qwen4's 8192 -> 260 projections.
    for (int n : {32, 256, 2016, 2048, 2080, 8192}) {
        for (int cols : {4, 8, 12, 32, 36, 64, 260, 1024}) {
            if (cols == 1024 && n != 256) continue;
            std::vector<block_q8_0> x(n / QK8_0);
            std::vector<block_q8_0x4> w(x.size() * (cols / 4));
            std::vector<float> ref(cols + 2, 123.f), got(cols + 2, 123.f);
            for (int trial = 0; trial < 10; ++trial) {
                // Finite FP16 scale bits, including signed zeros and subnormals.
                auto scale = [&]() -> uint16_t {
                    if (trial == 4) return rng() & 0x8000;
                    return (rng() & 0x8000) | (rng() % 0x7c00);
                };
                for (auto &b : w) {
                    for (auto &q : b.qs) q = trial < 4 ? (trial < 2 ? -128 : 127) : int8_t(rng());
                    for (auto &d : b.d) d = scale();
                }
                for (auto &b : x) {
                    for (auto &q : b.qs) q = trial < 4 ? (trial % 2 ? 127 : -128) : int8_t(rng());
                    b.d = scale();
                }
                std::memset(got.data() + 1, 0xff, cols * sizeof(float));
                ggml_gemv_q8_0_4x8_q8_0(n, ref.data() + 1, cols, w.data(), x.data(), 1, cols);
                qwen_single8::multiply(n, got.data() + 1, w.data(), x.data(), cols);
                for (int i = 0; i < cols + 2; ++i) {
                    if (std::memcmp(&ref[i], &got[i], sizeof(float))) {
                        std::fprintf(stderr, "Mismatch n=%d cols=%d trial=%d index=%d: %a vs %a\n", n, cols, trial,
                                     i - 1, ref[i], got[i]);
                        return 1;
                    }
                }
                checks += cols;
            }
        }
    }
    std::printf("%d single-row Q8_0 results matched b13721 bitwise\n", checks);
}
