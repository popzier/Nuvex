// clang++ -O3 -std=c++17 -I Vendor/include Tests/MoeSum.cpp -o .build/MoeSum
#include "../Scripts/Native/MoeSum.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static ggml_tensor layout(int width, int stride, int tokens, int gap = 0) {
    ggml_tensor src{};
    src.type = GGML_TYPE_F32;
    src.ne[0] = width;
    src.ne[1] = 8;
    src.ne[2] = tokens;
    src.ne[3] = 1;
    src.nb[0] = sizeof(float);
    src.nb[1] = stride * sizeof(float);
    src.nb[2] = (8 * stride + gap) * sizeof(float);
    src.nb[3] = tokens * src.nb[2];
    return src;
}

static bool check_layout() {
    for (int tokens : {0, 1, 2, 8, 9}) {
        const auto src = layout(2048, 2048, tokens);
        if (qwen_moe_sum::supports(&src, 2048, tokens) != (tokens >= 1 && tokens <= 8)) return false;
    }
    const auto valid = layout(2048, 2048, 4);
    if (qwen_moe_sum::supports(&valid, 2047, 4) || qwen_moe_sum::supports(&valid, 2048, 3)) return false;
    for (int test = 0; test < 9; ++test) {
        auto bad = valid;
        switch (test) {
            case 0: bad.type = GGML_TYPE_BF16; break;
            case 1: bad.ne[1] = 7; break;
            case 2: bad.ne[2] = 2; break;
            case 3: bad.ne[3] = 2; break;
            case 4: bad.nb[0] *= 2; break;
            case 5: bad.nb[1] -= sizeof(float); break;
            case 6: ++bad.nb[1]; break;
            case 7: bad.nb[2] -= sizeof(float); break;
            case 8: ++bad.nb[2]; break;
        }
        if (qwen_moe_sum::supports(&bad, 2048, 4)) return false;
    }
    return true;
}

static int check(int width, int stride, int tokens, int gap, std::mt19937 & rng) {
    auto src = layout(width, stride, tokens, gap);
    if (!qwen_moe_sum::supports(&src, width, tokens)) return -1;
    const int token_stride = 8 * stride + gap;
    std::vector<float> input(token_stride * tokens);
    std::uniform_real_distribution<float> random(-16.0f, 16.0f);
    for (float & x : input) x = random(rng);
    std::vector<float> reference(width * tokens);
    for (int t = 0; t < tokens; ++t) {
        float * in = input.data() + t * token_stride;
        // Regrouping the additions or starting from +0 changes these bits.
        const float cancellation[] = {1e20f, 1, -1e20f, float(t+1), 0, 0, 0, 0};
        for (int e = 0; e < 8; ++e) {
            in[e * stride] = cancellation[e];
            if (width > 1) in[e * stride + 1] = -0.0f;
        }
        for (int i = 0; i < width; ++i) {
            volatile float sum = in[i];
            for (int e = 1; e < 8; ++e) sum = sum + in[e * stride + i];
            reference[t * width + i] = sum;
        }
    }
    src.data = input.data();
    const auto original = input;
    int checks = 0;
    for (int nth = 1; nth <= 8; ++nth) {
        // Check each worker's writes, including untouched columns and guards.
        std::vector<float> actual(reference.size() + 2, -999.0f), expected = actual;
        ggml_tensor dst{};
        dst.src[0] = &src;
        dst.data = actual.data() + 1;
        for (int ith = nth - 1; ith >= 0; --ith) {
            qwen_moe_sum::compute(&dst, ith, nth, nullptr);
            for (int t = 0; t < tokens; ++t) {
                for (int i = width * ith / nth; i < width * (ith + 1) / nth; ++i) {
                    expected[t * width + i + 1] = reference[t * width + i];
                    ++checks;
                }
            }
            if (std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float))) {
                std::fprintf(stderr, "MoE mismatch width=%d stride=%d tokens=%d gap=%d worker=%d/%d\n",
                             width, stride, tokens, gap, ith, nth);
                return -1;
            }
        }
    }
    if (std::memcmp(input.data(), original.data(), original.size() * sizeof(float))) return -1;
    return checks;
}

int main() {
    if (!check_layout()) {
        std::fprintf(stderr, "MoE layout guard mismatch\n");
        return 1;
    }
    std::mt19937 rng(3504);
    int checks = 0;
    for (int width : {1, 3, 7, 8, 15, 31, 128, 2048, 2049}) {
        for (int stride : {width, width + 3}) {
            for (int tokens = 1; tokens <= 8; ++tokens) {
                for (int gap : {0, 7}) {
                    const int n = check(width, stride, tokens, gap, rng);
                    if (n < 0) return 1;
                    checks += n;
                }
            }
        }
    }
    std::printf("%d MoE outputs matched seven sequential FP32 additions bit for bit\n", checks);
}
