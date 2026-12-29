#include "ggml.h"
#include "vec.h"
#include "ExactProjection.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using B = ggml_bf16_t;
constexpr int N = 2048, R = 4, M = 32, S = M + 11;
B w[M * N], a[R * N];
double da[R * N];
float x[M * N], y[R * N];
float ref[S * R + 2], out[S * R + 2];
static void compare(int n, int trial) {
    for (size_t j = 0; j < std::size(ref); ++j)
        if (memcmp(out + j, ref + j, 4)) {
            std::fprintf(stderr, "mismatch n=%d trial=%d j=%zu %a vs %a\n", n, trial, j, ref[j], out[j]);
            std::exit(1);
        }
}
int main() {
    std::mt19937 rng{8783};
    // Check all exponent/mantissa patterns individually, including +/-0, NaN and infinity.
    float dummy[2];
    for (int b = 0; b < 65536; ++b) {
        a[6].bits = (uint16_t)b;
        bool ok = qwen_bf_expand(a, da, 8);
        const int mag = b & 32767;
        if (ok != (mag == 0 || (mag >= 0x2000 && mag < 0x5e80)))
            return 2;
    }
    memset(a, 0, sizeof a);
    qwen_bf_expand(a, da, 4096);
    for (int b = 0; b < 65536; ++b) {
        w[(b + 37) % N].bits = (uint16_t)b;
        bool ok = qwen_bf_exact(w, da, dummy, 1, 2);
        const int mag = b & 32767;
        if (ok != (mag == 0 || (mag >= 0x2000 && mag < 0x6000)))
            return 3;
        w[(b + 37) % N].bits = 0;
    }
    std::puts("All 65536 BF16 bit patterns checked separately for input and weight guards");
    int nchecked = 0;
    for (int n : {2, 3, 4})
        for (int trial = 0; trial < 32; ++trial) {
            std::fill_n(ref, std::size(ref), -12.5f);
            memcpy(out, ref, sizeof out);
            for (auto &u : w)
                u.bits = (rng() & 0x8000) | (0x2000 + rng() % 0x4000);
            for (auto &u : a)
                u.bits = (rng() & 0x8000) | (0x2000 + rng() % 0x3e80);
            if (trial == 0 || trial == 1) {
                for (auto &u : a)
                    u.bits = trial ? 0x5e7f : 0x2000;
                for (auto &u : w)
                    u.bits = trial ? 0x2000 : 0x5fff;
            }
            if (trial == 2) {
                for (auto &u : w)
                    u.bits = rng() & 0x8000;
            }
            if (trial == 3) {
                for (auto &u : a)
                    u.bits = rng() & 0x8000;
            }
            if (trial >= 4 && trial < 11) {
                for (int r = 0; r < M; ++r) {
                    w[N * r + ((trial + r) % N)].bits = (r & 1 ? 0x1fff : 0x6000);
                    w[N * r + 1923].bits = (r & 2 ? 1 : 0x7f70);
                }
            }
            if (!qwen_bf_expand(a, da, n * N))
                return 4;
            for (int t = 0; t < n; ++t)
                for (int r = 0; r < M; ++r)
                    ref[1 + t * S + r] = (float)qwen_bf16_dot(N, w + r * N, a + t * N);
            qwen_bf_tile(w, a, da, out + 1, S, n, M);
            compare(n, trial);
            nchecked += n * M;
        }
    std::printf("BF16 %d outputs matched BF16Dot.h bitwise\n", nchecked);
    nchecked = 0;
    std::uniform_real_distribution<float> rand(-0.125f, 0.125f);
    for (int trial = 0; trial < 24; ++trial) {
        std::fill_n(ref, std::size(ref), -12.5f);
        memcpy(out, ref, sizeof out);
        for (float &u : x)
            u = rand(rng);
        for (float &u : y)
            u = rand(rng);
        for (int t = 0; t < 3; ++t)
            for (int r = 0; r < M; ++r)
                ggml_vec_dot_f32(N, ref + 1 + t * S + r, 0, x + r * N, 0, y + t * N, 0, 1);
        for (int r = 0; r < M; r += 2)
            qwen_router_three(x + r * N, y, out + 1 + r, S);
        compare(3, trial);
        nchecked += 3 * M;
    }
    std::printf("F32 %d outputs matched ggml_vec_dot_f32 bitwise\n", nchecked);
}
