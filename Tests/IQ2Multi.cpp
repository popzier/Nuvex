#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu/quants.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <type_traits>

#include "IQ2Multi.h"
#include "Fold/IQ2XSMulti.h"

template<typename Weight> static int check(int nb, int inputs) {
    constexpr bool xs = std::is_same_v<Weight, block_iq2_xs>;
    auto upstream = xs ? ggml_vec_dot_iq2_xs_q8_K : ggml_vec_dot_iq2_xxs_q8_K;
    auto single = xs ? qwen_iq2_xs_rows : qwen_iq2_rows;
    auto pair = xs ? qwen_iq2_xs_shared : qwen_iq2_xxs_shared;
    auto project = xs ? qwen_iq2_xs_multi : qwen_iq2_xxs_multi;
    const int tile = nb == 2 ? 256 : 64;
    std::mt19937 rng(3517);
    int checked = 0;
    for (int rows : {0, 1, 2, 3, 5, 7, tile - 1, tile, tile + 1}) {
        std::vector<Weight> x(nb*rows);
        std::vector<block_q8_K> y(nb*inputs);
        std::vector<float> expected(inputs*(rows+2), -721.f), actual(expected);
        std::vector<const void *> vy(inputs);
        std::vector<float *> dst(inputs);
        auto run = [&](bool multi) {
            for (int i = 0; i < inputs; i++) dst[i] = &actual[i*(rows+2) + 1];
            const auto *w = x.data();
            if (multi) {
                project(nb,rows,inputs,dst.data(),w,vy.data());
            } else {
                pair(nb,rows,dst[0],dst[1],w,vy[0],vy[1]);
                if (inputs == 3) single(nb,rows,dst[2],w,vy[2]);
                else pair(nb,rows,dst[2],dst[3],w,vy[2],vy[3]);
            }
        };
        for (int test = 0; test < 8; ++test) {
            for (auto &w : x) {
                w.d = (rng() & 0x8000) | (rng()%0x7c00);
                for (auto &a : w.qs) a = test < 2 ? (test ? 0xffff : 0) : rng();
                if constexpr (xs) {
                    for (auto &s : w.scales) s = test < 4 ? 255 : rng();
                } else if (test == 2 || test == 3) for (int k = 0; k < 32; k += 4) {
                    w.qs[k] = w.qs[k+1] = 0x3939;
                    w.qs[k+2] = 0;
                    w.qs[k+3] = 0xf000;
                }
            }
            for (auto &a : y) {
                a.d = (float)int32_t(rng()) * 0x1p-31f;
                for (auto &v : a.qs) v = test < 4 ? (test%2 ? 127 : -128) : int8_t(rng());
                if (test == 2 || test == 3) a.qs[1] += test == 2 ? 1 : -1;
            }
            for (int i = 0; i < inputs; i++) {
                vy[i] = y.data() + (test == 6 ? 0 : i*nb);
                for (int r = 0; r < rows; ++r) {
                    upstream(nb*256, &expected[i*(rows+2)+r+1], 0,
                                            x.data()+r*nb, 0, vy[i], 0, 1);
                }
            }
            for (bool multi : {false,true}) {
                std::fill(actual.begin(), actual.end(), -721.f);
                run(multi);
                if (std::memcmp(actual.data(), expected.data(), expected.size()*sizeof(float))) {
                    std::fprintf(stderr,"mismatch nb=%d inputs=%d rows=%d case=%d multi=%d\n",nb,inputs,rows,test,multi);
                    return 1;
                }
            }
            checked += rows*inputs;
        }
    }
    std::printf("%s nb=%d inputs=%d: %d results matched b13721 and paired kernels bitwise.\n",
                xs ? "IQ2_XS" : "IQ2_XXS", nb, inputs, checked);
    return 0;
}

int main() {
    for (int nb : {2, 8, 3}) {
        for (int inputs : {3, 4}) {
            if (check<block_iq2_xxs>(nb, inputs) || check<block_iq2_xs>(nb, inputs)) return 1;
        }
    }
}
