// Optional small check-depth case for the simulator; no model required.
#include "repack.h"
#include "PackedQ8.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(197315);
    int checks = 0;
    for (int rows : {2, 3, 4})
        for (int n : {32, 256, 512, 2048, 4096, 8192, 8224})
            for (int cols : {4, 8, 12, 20, 28, 32, 36, 64, 68, 260}) {
                const int nb = n / QK8_0, stride = cols + 3;
                std::vector<block_q8_0x4> w(nb * cols / 4);
                std::vector<block_q8_0> x(nb * rows);
                std::vector<float> ref(stride * rows + 4, -123.5f), actual(ref);
                for (int t = 0; t < 5; ++t) {
                    for (auto &b : w) {
                        for (auto &d : b.d) d = (rng() % 0x7c00) | (rng() & 0x8000);
                        for (auto &q : b.qs) q = t < 2 ? -128 : int8_t(rng());
                    }
                    for (auto &b : x) {
                        b.d = (rng() % 0x7c00) | (rng() & 0x8000);
                        for (auto &q : b.qs) q = t < 2 ? (t ? 127 : -128) : int8_t(rng());
                    }
                    for (int r = 0; r < rows; ++r)
                        ggml_gemv_q8_0_4x8_q8_0(n, ref.data()+2+r*stride, stride,
                                                w.data(), x.data()+r*nb, 1, cols);
                    if (rows == 2)
                        qwen_packed8::pair(n, actual.data()+2, stride, w.data(), x.data(), cols);
                    else
                        qwen_packed8::multiply(n, actual.data()+2, stride, w.data(), x.data(), cols, rows);
                    if (std::memcmp(ref.data(), actual.data(), ref.size()*sizeof(float))) {
                        std::fprintf(stderr, "Q8 mismatch rows=%d n=%d cols=%d trial=%d\n", rows, n, cols, t);
                        return 1;
                    }
                    checks += rows * cols;
                }
            }
    std::printf("%d packed Q8 values matched GEMV\n", checks);
}
