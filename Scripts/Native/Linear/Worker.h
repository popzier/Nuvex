#pragma once
#include "Tile.h"

#include "Modes.h"

namespace qwen_linear {
using namespace qwen_multi4;
// All threads have already crossed the original Q8_K quantization barrier.
// Keep the interleave local to this worker and projection. No data survives
// the call. One copy covers all stolen chunks, including nonadjacent ones.
template<int rows>
static __attribute__((noinline)) void worker(const ggml_compute_params *p, int n, int stride,
                 const void *weight, const void *activation, float *out, int chunks) {
    const auto *a = static_cast<const block_q8_K *>(activation);
    const auto *w = static_cast<const block_q4_Kx8 *>(weight);
    const int blocks = n/QK_K;
    Input<(rows+1)/2> x[16];
    for (int b=0; b<blocks; ++b) {
        prepare(x[b],0,a[b],a[b+blocks]);
        if constexpr (rows > 2) prepare(x[b],1,a[b+2*blocks],a[b+(rows-1)*blocks]);
    }
    const int units = stride / 32;
    for (int task=p->ith; task<chunks; task=ggml_threadpool_chunk_add(p->threadpool,1)) {
        const int start = (units * task / chunks)*32;
        const int count = (units * (task+1)/chunks)*32 - start;
        const auto *bank = w + size_t(start/8)*blocks;
        #ifdef QWEN_LINEAR_CHUNKS
        execute<rows>(n,out+start,stride,bank,x,count);
        if (chunks==8) break;
#else
        if (policy==2) split<rows>(n,out+start,stride,bank,x,count);
        else execute<rows>(n,out+start,stride,bank,x,count);
#endif
    }
}
}
