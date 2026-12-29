// Standalone correctness check against the stock b13721 ARM GEMV dots.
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
#ifdef QWEN_FOLD
#include "Ternary.h"
#else
#include "ExpertIQ1.h"
#endif

struct alignas(64) Line {
    uint8_t bytes[64];
};

template <class W> static void randomize(W *x, int nr, std::mt19937 &rng, int trial) {
    for (int k = 0; k < nr * 8; ++k) {
        auto &w = x[k];
        const unsigned bits = (rng() & 0x8000u) | (rng() % 0x7c00u);
        for (auto &q : w.qs)
            q = trial < 4 ? (trial & 1 ? 255 : 0) : rng();
        if constexpr (std::is_same_v<W, block_iq1_m>) {
            for (auto &h : w.qh)
                h = trial < 4 ? ((trial & 1 ? 0x77 : 0) | (trial & 2 ? 0x88 : 0)) : rng();
            for (int j = 0; j < 4; ++j) {
                const unsigned sc = trial < 4 ? 4095 : (rng() & 4095);
                w.scales[2 * j] = sc;
                w.scales[2 * j + 1] = (sc >> 8) | (((bits >> (4 * j)) & 15) << 4);
            }
        } else {
            w.d = bits;
            for (auto &h : w.qh)
                h = trial < 4 ? (0x7000 | (trial & 1 ? 4095 : 0) | (trial & 2 ? 0x8000 : 0)) : rng();
        }
    }
}
static void activations(block_q8_K *y, std::mt19937 &rng, int trial) {
    for (int k = 0; k < 32; ++k) {
        auto &v = y[k];
        v.d = (float)(int32_t)rng() * 0x1p-31f;
        if (trial == 4 || (trial == 6 && k % 3 == 0))
            v.d = 0;
        memset(v.bsums, 0, sizeof v.bsums);
        for (int i = 0; i < 256; ++i) {
            v.qs[i] = v.d == 0 ? 0 : trial < 4 ? (trial & 2 ? 127 : -128) : int8_t(rng());
            v.bsums[i / 16] += v.qs[i];
        }
    }
}
template <class W, class Ref, class Pack, class Run>
static bool test(const char *name, Ref reference, Pack pack, Run run) {
#ifdef QWEN_FOLD
    constexpr size_t stride = 8 * 76;
#else
    constexpr size_t stride = 8 * 144;
#endif
    std::mt19937 rng(7395);
    block_q8_K y[32];
    int checks = 0;
    for (int nr : {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 32, 63, 64, 65, 128, 512}) {
#ifdef QWEN_FOLD
        if (nr % 4 != 0) continue;
#endif
        std::vector<W> w(nr * 8);
        std::vector<Line> storage(nr * stride / 64 + 2);
        auto *p = reinterpret_cast<uint8_t *>(storage.data() + 1);
        for (int trial = 0; trial < 10; ++trial) {
            randomize(w.data(), nr, rng, trial);
            activations(y, rng, trial);
            std::memset(storage.data(), 0x55, storage.size() * sizeof(Line));
            pack(nr, p, w.data());
            for (int i = 0; i < 64; ++i)
                if (storage.front().bytes[i] != 0x55 || storage.back().bytes[i] != 0x55) {
                    std::fprintf(stderr, "%s pack overrun nr=%d trial=%d\n", name, nr, trial);
                    return false;
                }
            for (int count = 1; count <= 4; ++count) {
                const void *act[4] = {};
                float *dst[4] = {};
                constexpr float guard = -777.f;
                std::vector<float> out[4];
                for (int s = 0; s < count; ++s) {
                    act[s] = y + 8 * (trial == 5 ? 0 : s);
                    out[s].assign(nr + 2, guard);
                    dst[s] = out[s].data() + 1;
                }
                if (nr == 512) {
                    for (int r = 0; r < nr; r += 64) {
                        float *tile[4] = {};
                        for (int s = 0; s < count; ++s)
                            tile[s] = dst[s] + r;
                        run(64, count, tile, p + r * stride, act);
                    }
                } else
                    run(nr, count, dst, p, act);
                for (int s = 0; s < count; ++s) {
                    if (out[s].front() != guard || out[s].back() != guard) {
                        std::fprintf(stderr, "%s output overrun nr=%d trial=%d count=%d token=%d\n", name, nr,
                                     trial, count, s);
                        return false;
                    }
                    for (int r = 0; r < nr; ++r) {
                        float ref;
                        reference(2048, &ref, 0, w.data() + 8 * r, 0, act[s], 0, 1);
                        if (memcmp(&ref, dst[s] + r, sizeof(float))) {
                            std::fprintf(stderr,
                                         "%s nr=%d trial=%d count=%d token=%d row=%d expected=%a actual=%a\n",
                                         name, nr, trial, count, s, r, ref, dst[s][r]);
                            return false;
                        }
                        ++checks;
                    }
                }
            }
        }
    }
    std::printf("%s: %d outputs match b13721 bitwise, including 64-row slices.\n", name, checks);
    return true;
}

int main() {
#ifdef QWEN_FOLD
    return test<block_iq1_s>("Ternary IQ1_S", ggml_vec_dot_iq1_s_q8_K, qwen_fold_pack, qwen_fold_run) ? 0 : 1;
#else
    if (!test<block_iq1_s>("IQ1_S", ggml_vec_dot_iq1_s_q8_K, qwen_pack_iq1_s, qwen_run_iq1_s))
        return 1;
    if (!test<block_iq1_m>("IQ1_M", ggml_vec_dot_iq1_m_q8_K, qwen_pack_iq1_m, qwen_run_iq1_m))
        return 1;
#endif
}
