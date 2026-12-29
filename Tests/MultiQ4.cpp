#include "repack.h"
#include "MultiQ4.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(442442);
    int checks = 0;
    for (int rows : {2,3,4}) for (int cols : {8,16,40,64,72,384}) for (int blocks : {1,3,7,8,16,32,33}) {
#ifndef QWEN_TEST_PACKED4
        if (rows == 2) continue;
#endif
        const int n = blocks * QK_K;
        const size_t stride = cols + 13;
        std::vector<block_q4_Kx8> w(blocks * cols / 8);
        std::vector<block_q8_K> a(rows * blocks);
        std::vector<float> ref(rows * stride + 5), dst(rows * stride + 5);
        for (int trial = 0; trial < 14; ++trial) {
            for (auto & b : w) {
                for (auto & q : b.qs) q = trial < 2 ? 255 : rng();
                for (auto & s : b.scales) s = trial < 2 ? 255 : rng();
                for (auto & d : b.d) d = (rng() & 0x8000) | (rng() % 0x4800);
                for (auto & d : b.dmin) d = (rng() & 0x8000) | (rng() % 0x4800);
            }
            int k = 0;
            for (auto & b : a) {
                b.d = static_cast<int32_t>(rng()) / 2147483648.0f;
                if (trial == 4 + k/blocks || (trial == 8 && (k & 1))) b.d = 0.0f;
                ++k;
                std::memset(b.bsums, 0, sizeof b.bsums);
                for (int i = 0; i < QK_K; ++i) {
                    int q = int8_t(rng());
                    if (trial == 0) q = -128;
                    if (trial == 1) q = 127;
                    if (trial == 2) q = (i%32 == 0) ? -128 : 0;
                    if (trial == 3) q = (i%32 == 0) ? -127 : 0;
                    b.qs[i] = b.d == 0.0f ? 0 : q;
                    b.bsums[i/16] += b.qs[i];
                }
            }
            std::fill(ref.begin(), ref.end(), -97.f);
            std::fill(dst.begin(), dst.end(), -97.f);
            auto *out = ref.data() + 3;
            auto *tail = a.data() + 2*blocks;
            qwen_pair::multiply(n, out, stride, w.data(), a.data(), cols);
            if (rows == 4) qwen_pair::multiply(n, out + 2*stride, stride, w.data(), tail, cols);
            else if (rows == 3) qwen_single::multiply(n, out + 2*stride, w.data(), tail, cols);
#ifdef QWEN_TEST_PACKED4
            if (rows == 2) qwen_multi4::pair(n, dst.data()+3, stride, w.data(), a.data(), cols);
            else
#endif
                qwen_multi4::multiply(n, dst.data()+3, stride, w.data(), a.data(), cols, rows);
            if (std::memcmp(ref.data(), dst.data(), ref.size()*sizeof(float))) {
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (std::memcmp(&ref[i], &dst[i], sizeof(float))) {
                        std::fprintf(stderr, "Rows %d, cols %d, n %d, trial %d, offset %zu: expected %a, got %a\n",
                            rows, cols, n, trial, i, ref[i], dst[i]);
                        break;
                    }
                }
                return 1;
            }
            checks += rows*cols;
        }
    }
    std::printf("%d multirow Q4_K values and all stride guards matched bitwise.\n", checks);
}
