// Compare each independent Q8_K row to b13721's original ARM GEMV.
#include "repack.h"
#include "MultiQ5.h"
#ifdef QWEN_DEPTH_CORE
#include "PackedQ5.h"
#endif
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(552553);
    int checks = 0;
    for (int rows : {2, 3, 4}) for (int cols : {8, 16, 40, 64, 72, 256, 384, 2048})
    for (int blocks : {1, 2, 3, 5, 7, 8, 9, 16, 32, 33}) {
        // Cover both the old 8-block and the new 32-block packing limits.
        if (cols > 384 && blocks != 8) continue;
        if (cols > 72 && blocks > 9) continue;
        const int n = blocks * QK_K;
        const size_t stride = cols + 13;
        constexpr size_t prefix = 3;
        std::vector<block_q5_Kx8> weights(blocks * cols / 8);
        std::vector<block_q8_K> inputs(rows * blocks);
        // A full extra row catches an unintended fourth store in the three-row case.
        std::vector<float> ref(prefix + (rows+1)*stride), actual(ref.size());
        for (int trial = 0; trial < (cols > 384 ? 4 : 20); ++trial) {
            const bool edge = cols <= 384 && trial < 10;
            for (auto & b : weights) {
                for (auto & q : b.qs) q = edge ? (trial < 2 ? 255 : 0) : rng();
                // Isolate all eight fifth-bit positions, including the last pair.
                for (auto & h : b.qh) h = edge ? (trial < 2 ? 255u : 1u << (trial-2)) : rng();
                for (auto & s : b.scales) s = edge ? 255 : rng();
                for (auto & d : b.d) d = rng() % 0x4800;
                for (auto & d : b.dmin) d = rng() % 0x4800;
            }
            for (int k = 0; k < rows * blocks; ++k) {
                auto & b = inputs[k];
                if (trial == 10 || trial == 11 + k/blocks || (trial == 15 && k%2)) {
                    // The upstream zero-block quantizer leaves previous sums intact.
                    b.d = 0.0f;
                    std::memset(b.qs, 0, sizeof b.qs);
                    continue;
                }
                b.d = static_cast<int32_t>(rng()) / 2147483648.0f;
                std::memset(b.bsums, 0, sizeof b.bsums);
                for (int i = 0; i < QK_K; ++i) {
                    b.qs[i] = edge ? (trial%2 ? 127 : -128) : int8_t(rng());
                    b.bsums[i/16] += b.qs[i];
                }
            }
            std::fill(ref.begin(), ref.end(), -97.0f);
            std::fill(actual.begin(), actual.end(), -97.0f);
            for (int r = 0; r < rows; ++r) {
                ggml_gemv_q5_K_8x8_q8_K(n, ref.data()+prefix+r*stride, stride,
                    weights.data(), inputs.data()+r*blocks, 1, cols);
            }
#ifdef QWEN_DEPTH_CORE
            qwen_packed5::multiply(n, actual.data()+prefix, stride, weights.data(), inputs.data(), cols, rows);
#else
            if (rows == 2) qwen_pair5::multiply(n, actual.data()+prefix, stride, weights.data(), inputs.data(), cols);
            else qwen_multi5::multiply(n, actual.data()+prefix, stride, weights.data(), inputs.data(), cols, rows);
#endif
            if (std::memcmp(ref.data(), actual.data(), ref.size()*sizeof(float))) {
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (std::memcmp(&ref[i], &actual[i], sizeof(float))) {
                        std::fprintf(stderr, "Q5_K rows=%d cols=%d n=%d trial=%d offset=%zu expected %a got %a\n",
                            rows, cols, n, trial, i, ref[i], actual[i]);
                        break;
                    }
                }
                return 1;
            }
            checks += rows*cols;
        }
    }
    std::printf("%d multirow Q5_K values and all stride guards matched b13721 GEMV bitwise.\n", checks);
}
