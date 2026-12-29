#include "repack.h"
#include "PairQ4.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>

int main() {
    std::mt19937 rng(7332);
    int checks = 0;
    for (int cols : {8, 16, 40, 56, 64, 72, 256, 384}) for (int blocks : {1, 2, 5, 8, 9, 16, 32}) {
        const int n = blocks * 256;
        const int stride = cols + 3;
        std::vector<block_q4_Kx8> w(blocks * cols / 8);
        std::vector<block_q8_K> a(2 * blocks);
        std::vector<float> old(2 * stride), current(2 * stride);
        auto single = [&]() {
            for (int r = 0; r < 2; ++r)
                ggml_gemv_q4_K_8x8_q8_K(n, old.data() + r * stride, stride,
                    w.data(), a.data() + r * blocks, 1, cols);
        };
        auto pair = [&]() { qwen_pair::multiply(n, current.data(), stride, w.data(), a.data(), cols); };
        for (int trial=0; trial<32; ++trial) {
            for (auto & block : w) {
                for (auto & q : block.qs) q = trial < 2 ? 255 : rng();
                for (auto & s : block.scales) s = trial < 2 ? 255 : rng();
                for (auto & d : block.d) d = rng() % 0x4200;
                for (auto & d : block.dmin) d = rng() % 0x4200;
            }
            for (auto & block : a) {
                block.d = double(int32_t(rng())) / 2147483648.0;
                memset(block.bsums, 0, sizeof block.bsums);
                for (int i=0;i<256;++i) {
                    // Exercise half-way carries in the signed 8-bit split.
                    block.qs[i] = trial < 2 ? (trial ? 127 : -128) :
                                  trial == 2 ? -4 : trial == 3 ? 4 : trial == 4 ? -12 :
                                  trial == 5 ? 0 : int8_t(rng());
                    block.bsums[i/16] += block.qs[i];
                }
            }
            single();
            pair();
            if (memcmp(old.data(), current.data(), old.size()*sizeof(float))) {
                for (size_t j=0;j<old.size();++j) if (old[j] != current[j]) {
                    fprintf(stderr, "Mismatch %d %d %d %zu: %g vs %g\n",cols, blocks,trial,j,old[j],current[j]);
                    break;
                }
                return 1;
            }
            checks += cols * 2;
        }
        if (cols==256 && blocks==8) {
            for (int rep = 0; rep < 4; ++rep) {
                auto t0 = std::chrono::steady_clock::now();
                for (int k=0; k<500; ++k) {
                    if ((rep == 0 || rep == 3)) single(); else pair();
                    asm volatile("":::"memory");
                }
                printf("%s, 500 repeats: %.2f ms\n", (rep == 0 || rep == 3) ? "two GEMVs" : "paired I8MM",
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t0).count());
            }
        }
    }
    printf("%d paired results matched the original GEMV\n",checks);
}
