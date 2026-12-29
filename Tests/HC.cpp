#include "HC.h"
#include "repack.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
extern "C" void quantize_row_q8_0(const float *, void *, int64_t);
std::mt19937 rng(13721);
volatile float sink;

struct HCParams {
    int ith;
    void *wdata;
    size_t wsize;
    int *syncs;
};
static inline void qwen_team_sync(const HCParams *params) { ++*params->syncs; }

template <int R, int Mode>
__attribute__((noinline)) void run(const float *x, const block_q8_0x4 *w, float *out, block_q8_0 *raw,
                                   qwen_hc::Input<R> *p) {
    for (int id = 0; id < 8; ++id) {
        if constexpr (Mode == 0)
            quantize_row_q8_0(x + 1024 * id * R, raw + 32 * id * R, 1024 * R);
        if constexpr (Mode == 1) {
            block_q8_0 tmp[R * 32];
            for (int r = 0; r < R; ++r)
                quantize_row_q8_0(x + 1024 * id + r * 8192, tmp + r * 32, 1024);
            qwen_packed8::pack<R>(32, p + 32 * id, tmp);
        }
        if constexpr (Mode >= 2)
            qwen_hc::prepare<R>(p, x, id);
    }
    for (int id = 0; id < 8; ++id) {
        if constexpr (Mode == 0)
            qwen_packed8::run<R>(8192, out + id * 32, 260, w + id * 8 * 256, raw, id == 7 ? 36 : 32);
        else if constexpr (Mode == 1) {
            for (int g = id * 8; g < id * 8 + 8; g += 2)
                qwen_packed8::tile<R, 2>(256, out + 4 * g, 260, w + g * 256, p);
            if (id == 7)
                qwen_packed8::tile<R, 1>(256, out + 256, 260, w + 64 * 256, p);
        } else
            qwen_hc::execute<R>(p, w, out, id);
    }
}
template <int R> void check() {
    std::vector<block_q8_0x4> w(65 * 256);
    std::vector<float> x(R * 8192), a(260 * R + 1, 123.f), b(a);
    block_q8_0 raw[256 * R];
    qwen_hc::Input<R> p[256], ref[256];
    auto fn = std::vector{run<R, 0>, run<R, 1>, run<R, 2>};
    for (int t = 0; t < 4; ++t) {
        for (auto &z : w) {
            for (auto &d : z.d)
                d = (rng() % 0x7c00) | (rng() & 0x8000);
            for (auto &q : z.qs)
                q = t ? int8_t(rng()) : -128;
        }
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = !t       ? 0.f
                   : t == 1 ? (i % 32 == 0 ? 127.f : (float(i % 128) - 64.5f))
                            : int32_t(rng()) * 1e-8f;
        quantize_row_q8_0(x.data(), raw, 8192 * R);
        qwen_packed8::pack<R>(256, ref, raw);
        for (int r = 0; r < R; ++r)
            ggml_gemv_q8_0_4x8_q8_0(8192, a.data() + 260 * r, 260, w.data(), raw + r * 256, 1, 260);
        for (size_t k = 0; k < fn.size(); ++k) {
            std::fill(b.begin(), b.end(), 123.f);
            memset(p, 0, sizeof(p));
            fn[k](x.data(), w.data(), b.data(), raw, p);
            if (memcmp(a.data(), b.data(), 4 * a.size()) || (k && memcmp(p, ref, sizeof(p)))) {
                fprintf(stderr, "fail R%d t%d mode%zu\n", R, t, k);
                abort();
            }
        }
    }
    // The reference buffer pre-seeds all peer regions. Each run overwrites
    // its own slice before the mock barrier. This checks dispatch, alignment
    // and fallback; it is not a test of threadpool synchronization.
    alignas(16) unsigned char mem[sizeof(p) + 17];
    int syncs = 0;
    HCParams args = {0, mem + 1, sizeof(p) - 1, &syncs};
    memset(mem, 0x3f, sizeof(mem));
    if (qwen_hc::run<R>(&args, x.data(), w.data(), b.data()) || syncs)
        abort();
    for (auto byte : mem)
        if (byte != 0x3f)
            abort();
    args.wsize = qwen_hc::scratch(R);
    auto *aligned = reinterpret_cast<qwen_hc::Input<R> *>(mem + 16);
    for (int i = 0; i < 256; ++i)
        ::new (aligned + i) qwen_hc::Input<R>(ref[i]);
    std::fill(b.begin(), b.end(), 123.f);
    for (int id = 0; id < 8; ++id) {
        args.ith = id;
        memset(aligned + id * 32, 0, 32 * sizeof(*aligned));
        if (!qwen_hc::run<R>(&args, x.data(), w.data(), b.data()))
            abort();
    }
    if (syncs != 8 || mem[15] != 0x3f || mem[sizeof(mem) - 1] != 0x3f || memcmp(aligned, ref, sizeof(p)) ||
        memcmp(a.data(), b.data(), 4 * a.size()))
        abort();
    std::vector<std::vector<double>> times(fn.size());
    for (int it = 0; it < 32; ++it)
        for (int j = 0; j < (int)fn.size(); ++j) {
            int k = (it + j) % fn.size();
            auto st = std::chrono::steady_clock::now();
            fn[k](x.data(), w.data(), b.data(), raw, p);
            double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - st).count();
            sink += b[0];
            if (it)
                times[k].push_back(us);
        }
    printf("R%d Team Stream HC us", R);
    for (auto &v : times) {
        std::sort(v.begin(), v.end());
        printf(" %.2f", v[v.size() / 2]);
    }
    puts("");
}
int main() {
    check<2>();
    check<3>();
    check<4>();
}
