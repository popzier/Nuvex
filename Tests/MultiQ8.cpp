#include "repack.h"
#include "PairQ8.h"
#include "SingleQ8.h"
#include "MultiQ8.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
extern "C" void quantize_row_q8_0(const float *, void *, int64_t);

std::mt19937 rng{7427};
size_t tested = 0, gemm_results = 0, quant_blocks = 0;
struct Fixture {
    int n, rows, cols, stride, nb;
    std::vector<block_q8_0x4> w, interleaved;
    std::vector<block_q8_0> a;
    std::vector<float> data, expected, out;
    Fixture(int k, int r, int c) : n(k), rows(r), cols(c), stride(c+7), nb(k/32),
        w(nb*c/4), interleaved(nb), a(nb*r), data(k*r), expected(r*stride+12,-123.4567f), out(expected) {}
    void fill(int trial) {
        for (auto &b : w) {
            for (auto &d : b.d) d = (rng()%0x7c00) | (rng()&0x8000);
            for (auto &q : b.qs) q = trial < 2 ? -128 : int8_t(rng());
        }
        for (auto &b : a) {
            b.d = (rng()%0x7c00) | (rng()&0x8000);
            for (auto &q : b.qs) q = trial < 2 ? (trial?127:-128) : int8_t(rng());
        }
        if (trial >= 6) {
            for (int j=0; j<rows*n; ++j)
                data[j] = trial==6 ? 0.f : trial==7 ? (j%32 ? float(j%23)-11.5f : 127.f) : int32_t(rng())*0x1p-27f;
            // Same 32-element worker boundaries as the proposed dense path.
            for (int i=0; i<8; ++i) {
                const int lo=(nb*rows*i+7)/8, hi=(nb*rows*(i+1)+7)/8;
                if (lo<hi) quantize_row_q8_0(data.data()+lo*32,a.data()+lo,(hi-lo)*32);
            }
        }
        if (rows==4) {
            for (int j=0; j<nb; ++j) for (int r=0; r<4; ++r) {
                interleaved[j].d[r] = a[r*nb+j].d;
                for (int s=0; s<4; ++s) std::memcpy(interleaved[j].qs + s*32 + r*8, a[r*nb+j].qs+s*8, 8);
            }
            if (trial>=6) {
                auto native=interleaved;
                ggml_quantize_mat_q8_0_4x8(data.data(), native.data(), n);
                if (memcmp(native.data(), interleaved.data(), nb*sizeof(block_q8_0x4)))
                    throw std::runtime_error("4x8 quantization differs");
                quant_blocks+=nb*4;
            }
        }
    }
    void one(float *s) {
        for (int r=0; r<rows; ++r)
            ggml_gemv_q8_0_4x8_q8_0(n,s+stride*r,stride,w.data(),a.data()+nb*r,1,cols);
    }
    void paired(float *s) {
        qwen_pair8::multiply(n,s,stride,w.data(),a.data(),cols);
        if (rows==4) qwen_pair8::multiply(n,s+2*stride,stride,w.data(),a.data()+2*nb,cols);
        else qwen_single8::multiply(n,s+2*stride,w.data(),a.data()+2*nb,cols);
    }
    void original(float *s) {
        if (rows==3) one(s);
        else ggml_gemm_q8_0_4x8_q8_0(n,s,stride,w.data(),interleaved.data(),4,cols);
    }
    void multi(float *s) { qwen_multi8::multiply(n,s,stride,w.data(),a.data(),cols,rows); }
    template<int g> void candidate(float *s) {
        if (rows==3) qwen_multi8::run<3,g>(n,s,stride,w.data(),a.data(),cols);
        else qwen_multi8::run<4,g>(n,s,stride,w.data(),a.data(),cols);
    }
    void check(int trial) {
        fill(trial);
        one(expected.data()+5);
        for (auto fn : {&Fixture::paired,&Fixture::multi,&Fixture::candidate<1>,&Fixture::candidate<2>,&Fixture::original}) {
            std::fill(out.begin(),out.end(),-123.4567f);
            (this->*fn)(out.data()+5);
            if (std::memcmp(expected.data(),out.data(),out.size()*sizeof(float))) {
                for (size_t j=0; j<out.size(); ++j) if (std::memcmp(expected.data()+j,out.data()+j,4)) {
                    std::fprintf(stderr,"rows=%d n=%d cols=%d trial=%d index=%zu old=%d expected=%a actual=%a\n",
                                 rows,n,cols,trial,j,fn==&Fixture::original,expected[j],out[j]); break;
                }
                throw std::runtime_error("different bits");
            }
        }
        tested+=cols*rows;
        if (rows==4) gemm_results+=cols*rows;
    }
};
int main() {
    for (int rows : {3,4}) for (int cols : {4,8,12,16,32,36,64,260})
        for (int nb : {1,2,5,8,16,32,64,256}) {
            Fixture f(nb*32,rows,cols);
            for (int trial=0;trial<12;++trial) f.check(trial);
        }
    std::printf("Q8: %zu matched GEMV, SingleQ8/PairQ8 and multi. Four-row GEMM %zu identical. Mat quant %zu blocks identical.\n",tested,gemm_results,quant_blocks);
}
