#pragma once

#include "ggml.h"

namespace qwen_moe_sum {

// [embedding, expert, token, 1], after the router weights have been applied.
// Read both GGML strides so views with padding retain their original layout.
static inline bool supports(const ggml_tensor * src, int64_t width, int64_t tokens) {
    return src->type == GGML_TYPE_F32 && width > 0 && src->ne[0] == width &&
           src->ne[1] == 8 && tokens >= 1 && tokens <= 8 && src->ne[2] == tokens &&
           src->ne[3] == 1 && src->nb[0] == sizeof(float) &&
           src->nb[1] % sizeof(float) == 0 &&
           src->nb[1] / sizeof(float) >= static_cast<size_t>(width) &&
           (tokens == 1 || (src->nb[2] % sizeof(float) == 0 && src->nb[2] / 8 >= src->nb[1]));
}

// ggml_custom_4d allocates a separate contiguous [embedding, token] output.
// Each worker owns the same columns for every token. Keep all seven FP32
// additions in order, with SIMD lanes covering independent columns.
static inline void compute(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * src = dst->src[0];
    const auto * input = static_cast<const float *>(src->data);
    auto * __restrict output = static_cast<float *>(dst->data);
    const size_t stride = src->nb[1] / sizeof(float);
    const size_t token_stride = src->nb[2] / sizeof(float);
    const int64_t width = src->ne[0];
    const int64_t begin = width * ith / nth;
    const int64_t end = width * (ith + 1) / nth;

    for (int64_t t = 0; t < src->ne[2]; ++t) {
        const float * in = input + t * token_stride;
        float * out = output + t * width;
        for (int64_t i = begin; i < end; ++i) {
            float sum = in[i];
            for (int expert = 1; expert < 8; ++expert) {
                sum += in[expert * stride + i];
            }
            out[i] = sum;
        }
    }
}

} // namespace qwen_moe_sum
