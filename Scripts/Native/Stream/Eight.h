#pragma once
#include <memory>
#include <new>

// Verification only. Work on two groups of four rows; reuse each packed
// group across all 32-column tiles instead of interleaving 7,760 times per group at
// the vocabulary projection. All weights stay in their CPU_REPACK layout.
#ifdef QWEN_TEST_PAIR
extern "C" void qwen_test_eight();
#endif
namespace qwen_eight {
template <class T>
using Tile = std::conditional_t<
    std::is_same_v<T, block_q8_0>, qwen_packed8::Input<4>,
    std::conditional_t<std::is_same_v<T, block_q4_K>, qwen_multi4::Input<2>, qwen_packed5::Packed<2>>>;

template <class T> static inline size_t scratch(int n) {
    constexpr int k = std::is_same_v<T, block_q8_0> ? QK8_0 : QK_K;
    return 2 * (n / k) * sizeof(Tile<T>) + alignof(Tile<T>) - 1;
}

template <class T>
static bool run(const ggml_compute_params *params, ggml_from_float_t convert, int n, int cols, size_t stride,
                const float *x, const char *w, float *out) {
    constexpr bool q8 = std::is_same_v<T, block_q8_0>;
    constexpr bool q4 = std::is_same_v<T, block_q4_K>;
    constexpr int k = q8 ? QK8_0 : QK_K;
    using Block = std::conditional_t<q8, block_q8_0, block_q8_K>;
    using Packed = Tile<T>;
    const int nb = n / k;
    size_t size = params->wsize;
    void *start = params->wdata;
    auto *p = static_cast<Packed *>(std::align(alignof(Packed), 2 * nb * sizeof(Packed), start, size));
    if (!p) return false;
    const int id = params->ith;
#ifdef QWEN_TEST_PAIR
    if (id == 0) qwen_test_eight();
#endif
    // Four workers per group. Each prepares disjoint blocks with all four
    // corresponding rows, so no worker reads another's temporary storage.
    const int half = id / 4;
    const int first = (id % 4) * nb / 4;
    const int count = (id % 4 + 1) * nb / 4 - first;
    if (count) {
        Block tmp[8192 / k];
        for (int r = 0; r < 4; ++r)
            convert(x + (4 * half + r) * n + first * k, tmp + r * count, count * k);
        auto *dst = p + half * nb + first;
        for (int i = 0; i < count; ++i)
            ::new (dst + i) Packed;
        if constexpr (q8) {
            qwen_packed8::pack<4>(count, dst, tmp);
        } else {
            for (int i = 0; i < count; ++i) {
                if constexpr (q4) {
                    qwen_multi4::prepare(dst[i], 0, tmp[i], tmp[i + count]);
                    qwen_multi4::prepare(dst[i], 1, tmp[i + 2 * count], tmp[i + 3 * count]);
                } else {
                    qwen_packed5::prepare(dst[i], tmp + i, count, 4);
                }
            }
        }
    }
    const int chunks = cols <= 512 || n <= 512 ? 8 : 32;
    const int step = chunks == 8 ? (q8 ? 4 : 8) : 32;
    const int units = cols / step;
    if (chunks > 8 && id == 0) ggml_threadpool_chunk_set(params->threadpool, 8);
    qwen_team_sync(params);
    int task = id;
    do {
        const int begin = (units * task / chunks) * step;
        const int end = (units * (task + 1) / chunks) * step;
        for (int col = begin; col < end; col += 32) {
            const int len = std::min(32, end - col);
            const char *weight = w + stride * col;
            for (int h = 0; h < 2; ++h) {
                auto *z = out + col + h * 4 * cols;
                const auto *y = p + h * nb;
                if constexpr (q8)
                    qwen_packed8::execute<4>(n, z, cols, weight, y, len);
                else if constexpr (q4)
                    qwen_multi4::execute<4>(n, z, cols, weight, y, len);
                else
                    qwen_packed5::execute<2>(n, z, cols, weight, y, len, 4);
            }
        }
        if (chunks == 8) break;
        task = ggml_threadpool_chunk_add(params->threadpool, 1);
    } while (task < chunks);
    return true;
}
} // namespace qwen_eight
