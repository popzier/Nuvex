// Compile with the b13721 ggml-cpu include paths.
// Run both implementations one worker at a time to check the exact set
// of rows owned by each worker as well as all output bits and guard words.
#include "ggml-cpu-impl.h"
#include "ops.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Storage = std::vector<float>;
constexpr int guard = 19;
size_t values, distributed, fallback, aliases;
std::mt19937 random_values(0x524d5302);

ggml_tensor make_tensor(float *data, int width, int rows, int tokens, int pad = 0) {
    ggml_tensor t = {};
    t.type = GGML_TYPE_F32;
    t.data = data;
    t.ne[0] = width; t.ne[1] = rows; t.ne[2] = tokens; t.ne[3] = 1;
    t.nb[0] = sizeof(float);
    t.nb[1] = sizeof(float) * (width + pad);
    t.nb[2] = t.nb[1] * rows;
    t.nb[3] = t.nb[2] * tokens;
    return t;
}

void generate(Storage &v) {
    std::uniform_real_distribution<float> dist(-11.0f, 11.0f);
    for (size_t i = 0; i < v.size(); ++i) {
        float x = dist(random_values);
        if (i % 71 == 0) x = -0.f;
        if (i % 23 == 0) x *= 0x1p-64f;
        if (i % 29 == 0) x *= 0x1p+15f;
        v[i] = x;
    }
}

struct Case {
    int workers = 8, tokens = 2, channels = 4, width = 2048;
    int pad_x = 0, pad_y = 0, pad_w = 0;
    int weight_tokens = 0; // zero for plain RMS, one for broadcast, two for independent weights
    bool reverse = false, ref = false;
};

void run(const Case &c, bool expect_pair, float eps) {
    int rows = c.tokens * c.channels;
    int pitch = c.width + c.pad_y;
    Storage x(rows * (c.width + c.pad_x) + 2 * guard);
    Storage w(c.weight_tokens * c.channels * (c.width + c.pad_w) + 2 * guard);
    Storage y(rows * pitch + 2 * guard, -0x1p30f);
    generate(x); generate(w);
    if (eps == 1e-4f) std::fill(x.begin() + guard, x.begin() + guard + c.width, -0.f);
    auto initial = y, expected = y;
    auto input = make_tensor(x.data()+guard, c.width, c.channels, c.tokens, c.pad_x);
    auto weight = make_tensor(w.data()+guard, c.width, c.channels, c.weight_tokens, c.pad_w);
    auto rms = make_tensor(nullptr, c.width, c.channels, c.tokens, c.pad_y);
    auto mul = rms;
    rms.src[0] = &input;
    std::memcpy(rms.op_params, &eps, sizeof eps);
    mul.src[c.reverse ? 1 : 0] = &rms;
    mul.src[c.reverse ? 0 : 1] = &weight;
    auto &out = c.weight_tokens ? mul : rms;
    auto invoke = [&](Storage &dst, int worker, bool ref) {
        ggml_compute_params p = {};
        p.nth = c.workers; p.ith = worker; p.use_ref = ref;
        out.data = dst.data() + guard;
        if (c.weight_tokens) ggml_compute_forward_rms_norm_mul_fused(&p, &rms, &mul);
        else ggml_compute_forward_rms_norm(&p, &rms);
    };

    // use_ref retains the original row scheduling.
    for (int i=0; i<c.workers; ++i) invoke(expected, i, true);
    for (int i=c.workers-1; i>=0; --i) {
        invoke(y, i, c.ref);
        for (int row=0; row<rows; ++row) {
            int owner = expect_pair ? row % 8 : (row % c.channels) % c.workers;
            if (owner != i) continue;
            size_t pos = guard + pitch * row;
            std::copy_n(expected.data() + pos, c.width, initial.data() + pos);
        }
        if (std::memcmp(initial.data(), y.data(), y.size()*sizeof(float)))
            throw std::runtime_error("wrong worker, changed FP32 result, or padding modified");
    }
    if (std::memcmp(expected.data(), y.data(), y.size()*sizeof(float)))
        throw std::runtime_error("mismatched output");
    values += rows * c.width;
    if (expect_pair) ++distributed; else ++fallback;
}

void alias_case(bool overlap_weight, int shift, int tokens) {
    // In the original traversal worker 4 is idle. Exercise only that
    // worker to avoid asking the unmodified code to execute unsafe copies.
    Storage backing(2048 * 48), extra(2048 * 16);
    generate(backing); generate(extra);
    auto before = backing;
    auto *output = backing.data() + 2048 * 12;
    auto input = make_tensor(overlap_weight ? extra.data() : output + shift, 2048, 4, tokens);
    auto weight = make_tensor(overlap_weight ? output + shift : extra.data(), 2048, 4, 1);
    auto rms = make_tensor(output, 2048, 4, tokens), mul = rms;
    rms.src[0] = &input; mul.src[0] = &rms; mul.src[1] = &weight;
    ggml_compute_params p = {};
    p.ith = 4; p.nth = 8;
    if (!overlap_weight) ggml_compute_forward_rms_norm(&p, &rms);
    ggml_compute_forward_rms_norm_mul_fused(&p, &rms, &mul);
    if (std::memcmp(backing.data(), before.data(), backing.size()*sizeof(float)))
        throw std::runtime_error("alias fallback missing");
    ++aliases;
}
}

int main() {
#ifdef QWEN_TEST_UNPATCHED
    constexpr bool optimized = false;
#else
    constexpr bool optimized = true;
#endif
    for (int weights : {0,1,2}) for (bool reverse : {false,true}) {
        if (reverse && weights != 2) continue;
        Case c; c.weight_tokens = weights; c.reverse = reverse;
        for (float eps : {1e-4f, 1e-6f, 1e-7f, 1e-12f}) run(c, optimized, eps);
        for (int n : {3,4}) {
            auto d = c; d.tokens = n;
            if (weights == 2) d.weight_tokens = n;
            for (float eps : {1e-4f, 1e-6f, 1e-7f, 1e-12f}) run(d, optimized, eps);
            auto bad = d; bad.pad_x = 1; run(bad, false, 1e-5f);
            bad = d; bad.pad_y = 1; run(bad, false, 1e-5f);
            bad = d; bad.ref = true; run(bad, false, 1e-5f);
            bad = d; bad.workers = 4; run(bad, false, 1e-5f);
            if (weights) { bad = d; bad.pad_w = 1; run(bad, false, 1e-5f); }
        }
        for (int n : {1,3,4,7,9}) { auto d=c; d.workers=n; run(d,false,1e-6f); }
        for (int n : {1,5}) { auto d=c; d.tokens=n; d.weight_tokens=weights ? 1 : 0; d.reverse=false; run(d,false,1e-5f); }
        auto d=c; d.width=128; run(d,false,1e-6f);
        d=c; d.channels=3; run(d,false,1e-6f);
        d=c; d.pad_x=7; run(d,false,1e-6f);
        d=c; d.pad_y=9; run(d,false,1e-6f);
        if (weights) { d=c; d.pad_w=5; run(d,false,1e-6f); }
        d=c; d.ref=true; run(d,false,1e-6f);
    }
    for (bool w : {false,true}) for (int delta : {0,1,-1,2048,-2048,16383})
        for (int t : {2,3,4}) alias_case(w,delta,t);
    std::fprintf(stderr, "RMS rows: %zu distributed, %zu fallback, %zu alias checks, %zu FP32 results\n",
                 distributed, fallback, aliases, values);
}
