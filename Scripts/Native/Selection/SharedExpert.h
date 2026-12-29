#pragma once
#include "ggml.h"

namespace qwen_shared_expert {
// The output is a new allocation. Compute in the same FP32 order as
// ggml_mul followed by ggml_add, including rounding the product first.
static void combine(ggml_tensor *z, int ith, int nth, void *) {
#pragma clang fp contract(off)
    const auto *route = static_cast<const float *>(z->src[0]->data);
    const auto *shared = static_cast<const float *>(z->src[1]->data);
    const auto *scale = static_cast<const float *>(z->src[2]->data);
    auto *__restrict out = static_cast<float *>(z->data);
    const int begin = 2048 * ith / nth, end = 2048 * (ith+1) / nth;
    for (int t=0; t<z->ne[1]; ++t) {
        const float a = scale[t];
        for (int j=2048*t+begin; j<2048*t+end; ++j) {
            const float product = a * shared[j];
            out[j] = route[j] + product;
        }
    }
}

static inline ggml_tensor * build(ggml_context *ctx, ggml_tensor *route, ggml_tensor *shared, ggml_tensor *scale) {
    if (!route || !shared || !scale || route->ne[1] < 1 || route->ne[1] > 8) return nullptr;
    const int tokens = int(route->ne[1]);
    auto compact = [tokens](const ggml_tensor *a, int cols) {
        return a->type == GGML_TYPE_F32 && a->ne[0] == cols && a->ne[1] == tokens && a->ne[2] == 1 &&
               a->ne[3] == 1 && ggml_is_contiguous(a);
    };
    if (!compact(route,2048) || !compact(shared,2048) || !compact(scale,1)) return nullptr;
    ggml_tensor *args[] = {route,shared,scale};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, tokens, 1, 1, args, 3, combine, GGML_N_TASKS_MAX, nullptr);
}
} // namespace qwen_shared_expert
