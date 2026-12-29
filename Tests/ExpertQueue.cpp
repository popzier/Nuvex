// Exercise the actual simulator library with synthetic expert matrices. Each
// reference value uses the unmodified row API without the work queue.
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static bool check(ggml_type type, int width, int output, int rows) {
    ggml_context * ctx = ggml_init({96u << 20, nullptr, false});
    if (!ctx) return false;
    ggml_tensor * weights = ggml_new_tensor_3d(ctx, type, width, output, 256);
    ggml_tensor * source = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, rows, 1);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
    ggml_tensor * dst = ggml_mul_mat_id(ctx, weights, source, ids);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    auto * values = static_cast<float *>(source->data);
    std::mt19937 rng(10243);
    for (int i = 0; i < width*rows; ++i) values[i] = float(int(rng() % 509) - 254) / 80.f;
    const int32_t selected[] = {255, 14, 0, -1, 9, 52, 14, 91};
    memcpy(ids->data, selected, sizeof selected);
    auto * matrix = static_cast<unsigned char *>(weights->data);
    for (int id : selected) {
        if (id < 0) continue;
        auto * p = matrix + id * weights->nb[2];
        // Choose finite positive FP16 scales, including IQ1_M's split scale.
        for (size_t j = 0; j < weights->nb[2]; ++j) p[j] = 0x30 | (rng() & 15);
    }
    const auto * traits = ggml_get_type_traits_cpu(type);
    auto quantize = ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float;
    std::vector<float> q((ggml_row_size(traits->vec_dot_type, width)+3)/4);
    std::vector<float> expected(output * 8);
    for (int slot=0; slot<8; ++slot) {
        if (selected[slot] < 0) continue;
        quantize(values + (slot%rows)*width, q.data(), width);
        const auto * w = matrix + selected[slot]*weights->nb[2];
        for (int r=0; r<output; ++r) {
            float * ref = &expected[slot*output+r];
            traits->vec_dot(width, ref, 0, w + r*weights->nb[1], 0, q.data(), 0, 1);
            if (!std::isfinite(*ref)) return false;
        }
    }
    for (int workers : {1, 2, 3, 4, 6, 7, 8}) {
        memset(dst->data, 0xcd, ggml_nbytes(dst));
        const auto status = ggml_graph_compute_with_ctx(ctx, graph, workers);
        if (status != GGML_STATUS_SUCCESS || memcmp(dst->data, expected.data(), ggml_nbytes(dst))) {
            fprintf(stderr, "Expert mismatch: %s width=%d threads=%d\n",ggml_type_name(type),width,workers);
            return false;
        }
    }
    ggml_free(ctx);
    return true;
}

int main() {
    ggml_cpu_init();
    for (auto type : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS}) {
        if (!check(type, 2048, 512, 1) || !check(type, 512, 2048, 8)) return 1;
    }
    printf("Expert scheduling passed: 56 graphs, 573440 outputs, including repeated and inactive experts.\n");
}
