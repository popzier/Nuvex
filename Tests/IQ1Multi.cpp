#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu/quants.h"
#include <algorithm>
#include "IQ1Multi.h"
#include <cstdio>
#include <random>
#include <vector>
#include <type_traits>
#include <cstring>

template <typename Weight, typename Ref, typename Single, typename Rows, typename Shared, typename Multi>
static bool check(const char *label, Ref reference, Single single, Rows rows, Shared shared, Multi multi) {
    std::mt19937 rng(87434);
    int checks = 0;
    for (int nr : {0, 1, 2, 3, 4, 5, 6, 7, 8, 63, 64, 65, 127, 128, 129}) {
        std::vector<Weight> x(nr * 8);
        std::vector<block_q8_K> y(32);
        constexpr float guard = -153.25f;
        std::vector<float> first(nr + 2), second(nr + 2), plain(nr + 2);
        for (int trial = 0; trial < 8; trial++) {
            for (auto &w : x) {
                for (auto &q : w.qs) q = trial < 4 ? (trial & 1 ? 255 : 0) : rng();
                const uint16_t scale = (rng() & 0x8000u) | (rng() % 0x7c00u);
                if constexpr (std::is_same_v<Weight, block_iq1_m>) {
                    for (auto &h : w.qh)
                        h = trial < 4 ? (trial & 1 ? 0x77 : 0) | (trial & 2 ? 0x88 : 0) : rng();
                    for (int j = 0; j < 4; ++j) {
                        const unsigned field = trial < 4 ? 4095 : (rng() & 4095);
                        w.scales[2 * j] = field;
                        w.scales[2 * j + 1] = (field >> 8) | (((scale >> (4 * j)) & 15) << 4);
                    }
                } else {
                    w.d = scale;
                    const uint16_t flags = 0x7000 | (trial & 1 ? 4095 : 0) | (trial & 2 ? 0x8000 : 0);
                    for (auto &h : w.qh) h = trial < 4 ? flags : rng();
                }
            }
            for (auto &v : y) {
                v.d = (float)int32_t(rng()) * 0x1p-31f;
                memset(v.bsums, 0, sizeof v.bsums);
                for (int i = 0; i < 256; i++) {
                    v.qs[i] = trial < 4 ? (trial & 2 ? 127 : -128) : int8_t(rng());
                    v.bsums[i / 16] += v.qs[i];
                }
            }
            for (int count : {3,4}) {
                const void *act[4] = {y.data(), y.data()+8, y.data()+16, count == 4 ? y.data()+24 : nullptr};
                if (trial == 5) act[1] = act[2] = act[0];
                if (trial == 6 && count == 4) act[3] = act[1];
                float *ptr[4] = {};
                std::vector<float> out[4];
                for (int t = 0; t < count; ++t) {
                    out[t].assign(nr+2,guard);
                    ptr[t] = out[t].data()+1;
                }
                multi(nr, count, ptr, x.data(), act);
                for (int t = 0; t < count; ++t) {
                    if (out[t].front() != guard || out[t].back() != guard) return false;
                    rows(nr, plain.data()+1, x.data(), act[t]);
                    if ((t & 1) == 0 && t+1 < count)
                        shared(nr, first.data()+1, second.data()+1, x.data(), act[t], act[t+1]);
                    const auto &prev = t%2 ? second : t+1 < count ? first : plain;
                    for (int i = 0; i < nr; ++i) {
                        auto *w = x.data()+8*i;
                        float ref;
                        reference(2048,&ref,0,w,0,act[t],0,1);
                        const auto old = single(8,w,static_cast<const block_q8_K *>(act[t]));
                        if (memcmp(&old,&ref,4) || memcmp(&prev[i+1],&ref,4) ||
                            memcmp(&plain[i+1],&ref,4) || memcmp(ptr[t]+i,&ref,4)) {
                            std::fprintf(stderr,"%s nr=%d count=%d t=%d r=%d trial=%d expected=%a got=%a\n",
                                         label,nr,count,t,i,trial,ref,ptr[t][i]);
                            return false;
                        }
                        ++checks;
                    }
                }
            }
        }
    }
    std::printf("%s: %d outputs matched b13721 and single-row dots bitwise.\n", label, checks);
    return true;
}
int main() {
    if (!check<block_iq1_s>("IQ1_S", ggml_vec_dot_iq1_s_q8_K, qwen_iq1_s_dot, qwen_iq1_s_rows,
                            qwen_iq1_s_shared, qwen_iq1_s_multi))
        return 1;
    if (!check<block_iq1_m>("IQ1_M", ggml_vec_dot_iq1_m_q8_K, qwen_iq1_m_dot, qwen_iq1_m_rows,
                            qwen_iq1_m_shared, qwen_iq1_m_multi))
        return 1;
    return 0;
}
