// Check both SDOT paths against the release kernel on the original layout.
// The prompt path must convert back to exactly the same I8MM input bytes.
#include "repack.h"
#include "LaneQ4.h"
#define QWEN_SIM_LANE 1
#include "PairQ4.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    std::mt19937 rng(7331);
    int count = 0;
    for (int cols : {8, 16, 40, 56, 64, 72, 128, 256, 384, 7760, 12288}) {
        const int stride = cols + 7;
        std::vector<block_q4_Kx8> orig(cols), packed(cols);
        std::vector<block_q8_K> a(16);
        std::vector<block_q8_Kx4> b(16);
        std::vector<float> ref(stride * 8 + 1, -81), out = ref;
        for (int trial = 0; trial < (cols >= 1000 ? 1 : 15); ++trial) {
            for (int j = 0; j < cols; ++j) {
                auto &w = orig[j];
                for (auto &d : w.d) d = rng() % 0x4200;
                for (auto &d : w.dmin) d = rng() % 0x4200;
                for (auto &v : w.qs) v = trial < 2 && cols < 1000 ? 255 : rng();
                for (auto &v : w.scales) v = trial < 2 && cols < 1000 ? 255 : rng();
                auto &m = packed[j];
                m = w;
                for (int i = 0; i < 128; i += 4)
                    for (int x = 0; x < 8; ++x) memcpy(m.qs + 8 * i + 4 * x, w.qs + (i / 8) * 64 + 8 * x + i % 8, 4);
                qwen_lane::recompress(m);
                block_q4_Kx8 tmp;
                qwen_lane::restore(tmp, m);
                if (memcmp(&w, &tmp, sizeof(w))) throw std::runtime_error("repack changed weights");
            }
            for (auto &r : a) {
                r.d = trial == 2 ? 0.f : trial == 3 ? -0.f : int32_t(rng()) * 0x1p-31f;
                memset(r.bsums, 0, sizeof(r.bsums));
                for (int i = 0; i < 256; ++i) {
                    r.qs[i] = trial < 2 && cols < 1000 ? (trial ? -128 : 127) : (r.d == 0.f ? 0 : int8_t(rng()));
                    r.bsums[i / 16] += r.qs[i];
                }
                if (!r.d) memset(r.bsums, 0xa4, sizeof(r.bsums));
            }
            for (auto &r : b) {
                for (auto &d : r.d) d = int32_t(rng()) * 0x1p-31f;
                for (auto &q : r.qs) q = int8_t(rng());
                for (auto &s : r.bsums) s = int(rng() % 4096) - 2048;
            }
            auto check = [&](int rows) {
                if (memcmp(ref.data(), out.data(), ref.size() * sizeof(float)))
                    throw std::runtime_error("Q4_K result or padding mismatch");
                count += rows * cols;
            };
            auto reference = [&](int r) {
                ggml_gemv_q4_K_8x8_q8_K(2048, ref.data() + 1 + r * stride, stride, orig.data(), a.data() + r * 8, 1,
                                        cols);
            };
            reference(0);
            qwen_lane::multiply(2048, out.data() + 1, packed.data(), a.data(), cols);
            check(1);
            reference(1);
            qwen_pair::multiply(2048, out.data() + 1, stride, packed.data(), a.data(), cols);
            check(2);
            ggml_gemm_q4_K_8x8_q8_K(2048, ref.data() + 1, stride, orig.data(), b.data(), 8, cols);
            qwen_lane::gemm(out.data() + 1, stride, packed.data(), b.data(), 8, cols);
            check(8);
        }
    }
    printf("LaneQ4: %d bit-identical outputs\n", count);
}
