#include "ggml.h"
#include "../Scripts/Native/BF16Dot.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static float expand(ggml_bf16_t v) {
    uint32_t bits = uint32_t(v.bits) << 16;
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

int main() {
    std::mt19937 rng(93873);
    int checks = 0;
    for (int n : {0,1,3,7,8,9,15,16,17,31,32,127,255,512,1024,2048,4096,8192}) {
        std::vector<ggml_bf16_t> a(n + 1), b(n + 2);
        auto x = a.data() + 1;
        auto y = b.data() + 2;
        for (unsigned spread : {1,9,29,51}) {
            for (int attempt = 0; attempt < 64; ++attempt) {
                double ref = 0, scale = 0;
                for (int i = 0; i < n; ++i) {
                    auto next = [&] {
                        return uint16_t((rng() & 0x807f) | ((127 - spread / 2 + rng() % spread) << 7));
                    };
                    x[i].bits = next();
                    y[i].bits = next();
                    float product = expand(x[i]) * expand(y[i]);
                    ref += double(product);
                    scale += std::abs(double(product));
                }
                double simd = qwen_bf16_dot(n, x, y);
                if (!std::isfinite(simd) || std::abs(ref - simd) > scale * 1.0e-13 ||
                    (spread <= 9 && simd != ref)) {
                    std::fprintf(stderr, "BF16 dot mismatch n=%d spread=%u ref=%.16g got=%.16g\n",
                                 n, spread, ref, simd);
                    return 1;
                }
                ++checks;
            }
        }
    }
    std::printf("BF16 vector dot passed %d cases\n", checks);
}
