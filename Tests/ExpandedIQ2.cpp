// Lossless packing and dot products against the stock b13721 ARM kernels.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu/quants.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>
#include "IQ2Multi.h"
#include "ExpertIQ2.h"

struct alignas(64) Line {
    uint8_t bytes[64];
};

template <class X> static void test(int nb) {
    constexpr bool xs = std::is_same_v<X, block_iq2_xs>;
    const char *label = xs ? "IQ2_XS" : "IQ2_XXS";
    auto pack = xs ? qwen_pack_iq2_xs : qwen_pack_iq2_xxs;
    auto run = xs ? qwen_run_iq2_xs : qwen_run_iq2_xxs;
    auto reference = xs ? ggml_vec_dot_iq2_xs_q8_K : ggml_vec_dot_iq2_xxs_q8_K;
    std::mt19937 rng(298122);
    const int nr = nb == 2 ? 256 : 64;
    std::vector<X> w(nr * nb);
    std::vector<block_q8_K> y(4 * nb);
    std::vector<Line> storage(nr * nb * 144 / 64 + 2);
    std::memset(storage.data(), 0x3c, storage.size() * 64);
    auto *p = reinterpret_cast<uint8_t *>(storage.data() + 1);
    for (int trial = 0; trial < 8; ++trial) {
        for (auto &a : w) {
            a.d = (rng() & 0x8000u) | (rng() % 0x7c00u);
            for (auto &q : a.qs)
                q = trial < 2 ? (trial == 0 ? 0 : 65535) : rng();
            if constexpr (xs) {
                for (auto &s : a.scales)
                    s = trial < 4 ? 255 : rng();
            } else if (trial == 2 || trial == 3) {
                for (int j = 0; j < 32; j += 4) {
                    a.qs[j] = a.qs[j + 1] = 0x3939;
                    a.qs[j + 2] = 0;
                    a.qs[j + 3] = 0xf000;
                }
            }
        }
        for (auto &v : y) {
            v.d = trial == 4 ? 0.f : (float)int32_t(rng()) * 0x1p-31f;
            for (auto &q : v.qs)
                q = trial < 4 ? (trial % 2 ? 127 : -128) : int8_t(rng());
            if (trial == 2 || trial == 3)
                v.qs[1] += trial == 2 ? 1 : -1;
        }
        pack(nb, nr, p, w.data());
        for (int i = 0; i < 64; ++i) {
            if (storage.front().bytes[i] != 0x3c || storage.back().bytes[i] != 0x3c) {
                std::fprintf(stderr, "%s pack overrun nb=%d trial=%d\n", label, nb, trial);
                std::exit(1);
            }
        }
        for (int nt = 1; nt <= 4; ++nt) {
            std::vector<const void *> vy(nt);
            std::vector<float *> dst(nt);
            constexpr float guard = -735.f;
            std::vector<float> out[4];
            for (int t = 0; t < nt; ++t) {
                vy[t] = y.data() + (trial == 6 ? 0 : t * nb);
                out[t].assign(nr + 2, guard);
                dst[t] = out[t].data() + 1;
            }
            run(nb, nr, nt, dst.data(), p, vy.data());
            for (int t = 0; t < nt; ++t) {
                if (out[t].front() != guard || out[t].back() != guard) {
                    std::fprintf(stderr, "%s output overrun nb=%d trial=%d count=%d token=%d\n", label, nb, trial,
                                 nt, t);
                    std::exit(1);
                }
                for (int r = 0; r < nr; r++) {
                    float ref;
                    reference(nb * 256, &ref, 0, w.data() + nb * r, 0, vy[t], 0, 1);
                    if (std::memcmp(&ref, dst[t] + r, sizeof(float))) {
                        std::fprintf(stderr, "%s nb=%d trial=%d count=%d token=%d row=%d expected=%a actual=%a\n",
                                     label, nb, trial, nt, t, r, ref, dst[t][r]);
                        std::exit(1);
                    }
                }
            }
        }
    }
    std::printf("%s width=%d: %d outputs match b13721 bitwise.\n", label, nb * 256, 8 * nr * 10);
}

// Independently decode every grid/sign combination, including signed lane 7.
template <class X> static void exactPacking() {
    constexpr bool xs = std::is_same_v<X, block_iq2_xs>;
    constexpr int gridSize = xs ? 512 : 256;
    constexpr int n = 512;
    std::vector<X> x(n);
    std::vector<Line> storage(n * 144 / 64);
    auto *p = reinterpret_cast<const unsigned char *>(storage.data());
    const int8_t lut[16] = {8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -43, -25, -8};
    for (int first = 0; first < gridSize * 128; first += 32 * n) {
        for (int i = 0; i < n; ++i) {
            x[i].d = uint16_t(i * 137);
            for (int j = 0; j < 8; ++j) {
                uint64_t data = uint64_t((i + j) % 16) << 60;
                for (int k = 0; k < 4; ++k) {
                    const unsigned index = first + 32 * i + 4 * j + k;
                    if constexpr (xs)
                        x[i].qs[4 * j + k] = (uint16_t)index;
                    else
                        data |= (uint64_t(index & 255) << (8 * k)) | (uint64_t(index >> 8) << (32 + 7 * k));
                }
                if constexpr (xs)
                    x[i].scales[j] = uint8_t(i + j);
                else
                    std::memcpy(&x[i].qs[4 * j], &data, 8);
            }
        }
        (xs ? qwen_pack_iq2_xs : qwen_pack_iq2_xxs)(2, 256, storage.data(), x.data());
        for (int i = 0; i < n; ++i) {
            const auto *row = p + 144 * i;
            if (std::memcmp(row + 136, &x[i].d, 2)) {
                std::fprintf(stderr, "IQ2 packing mismatch gridSize=%d first=%d block=%d line=%d\n", gridSize,
                             first, i, __LINE__);
                std::exit(1);
            }
            for (int j = 0; j < 8; ++j) {
                if (row[128 + j] != (xs ? uint8_t(i + j) : (2 * ((i + j) % 16) + 1))) {
                    std::fprintf(stderr, "IQ2 packing mismatch gridSize=%d first=%d block=%d line=%d\n", gridSize,
                                 first, i, __LINE__);
                    std::exit(1);
                }
                for (int k = 0; k < 32; ++k) {
                    const int id = first + 32 * i + 4 * j + k / 8, lane = k % 8;
                    const uint64_t grid = xs ? iq2xs_grid[id % 512] : iq2xxs_grid[id % 256];
                    const int sign = int((ksigns64[id / gridSize] >> (lane * 8)) & 1) ? -1 : 1;
                    const int expected = sign * int((grid >> (lane * 8)) & 255);
                    const uint8_t code = (row[16 * j + k % 16] >> (k / 16 * 4)) & 15;
                    if (lut[code] != expected) {
                        std::fprintf(stderr, "IQ2 packing mismatch gridSize=%d first=%d block=%d line=%d\n",
                                     gridSize, first, i, __LINE__);
                        std::exit(1);
                    }
                }
            }
        }
    }
    std::printf("%d distinct signed 8-weight vectors losslessly packed.\n", gridSize * 128);
}

int main() {
    exactPacking<block_iq2_xxs>();
    exactPacking<block_iq2_xs>();
    for (int nb : {2, 8}) {
        test<block_iq2_xxs>(nb);
        test<block_iq2_xs>(nb);
    }
}
