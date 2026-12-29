#pragma once
#include <memory>
#include <new>
#include "Third.h"

// Only reachable from the arm64 simulator 8-worker MTP dispatch. Each
// worker owns a contiguous range of K blocks for *all* rows. Thus the
// existing pre-GEMM rendezvous also publishes the interleaved inputs.
namespace qwen_stream {
#ifdef QWEN_TEST_STREAM
// Selected between synchronous test graphs. No mutable globals in the app.
static int mode = 0;
static size_t seen = 0, shared = 0;
extern "C" void qwen_stream_select(int);
extern "C" size_t qwen_stream_shared();
extern "C" size_t qwen_stream_shared() { return shared; }
extern "C" size_t qwen_stream_seen();
extern "C" void qwen_stream_select(int m) {
    mode = m;
    seen = shared = 0;
}
extern "C" size_t qwen_stream_seen() { return seen; }
#else
static constexpr int mode = 1;
#endif

template <class T, int R>
using Tile = std::conditional_t<std::is_same_v<T, block_q8_0>, qwen_packed8::Input<R>,
                                std::conditional_t<std::is_same_v<T, block_q4_K>, qwen_multi4::Input<(R + 1) / 2>,
                                                   qwen_packed5::Packed<(R + 1) / 2>>>;

template <class T> static inline size_t scratch(int n, int rows) {
    constexpr int k = std::is_same_v<T, block_q8_0> ? QK8_0 : QK_K;
    static_assert(sizeof(Tile<T, 3>) == sizeof(Tile<T, 4>));
    return (n / k) * (rows == 2 ? sizeof(Tile<T, 2>) : sizeof(Tile<T, 4>)) + 15;
}

template <class T, int R>
static bool run(const ggml_compute_params *params, ggml_from_float_t convert, int n, int cols, size_t stride,
                const float *x, const char *w, float *out) {
    constexpr bool q8 = std::is_same_v<T, block_q8_0>;
    constexpr int k = q8 ? QK8_0 : QK_K;
    constexpr int width = q8 ? 4 : 8;
    using Block = std::conditional_t<q8, block_q8_0, block_q8_K>;
    using Packed = Tile<T, R>;
    constexpr bool q4 = std::is_same_v<T, block_q4_K>;
    constexpr bool third = std::is_same_v<T, block_q5_K> && R == 3;
    // Avoid idle workers for narrow inputs. For short outputs, sharing is
    // useful for Q5_K with an odd third row, and for the long Q8_0 inputs.
    if (n < 2048 || (q8 && n < 8192) || (!q8 && cols <= 512 && !third)) return false;
    const int nb = n / k;
    size_t size = params->wsize;
    void *start = params->wdata;
#ifdef QWEN_TEST_STREAM
    if (mode == 2) size = nb * sizeof(Packed) - 1;
    if (mode == 3 && size) {
        start = static_cast<char *>(start) + 1;
        --size;
    }
#endif
    auto *p = static_cast<Packed *>(std::align(alignof(Packed), nb * sizeof(Packed), start, size));
    if (!p) return false;
    const int id = params->ith;
#ifdef QWEN_TEST_STREAM
    if (id == 0) ++shared;
#endif
    const int first = nb * id / 8, count = nb * (id + 1) / 8 - first;
    if (count) {
        // Upper bound follows from the dispatch guard n <= 8192.
        Block tmp[R * (8192 / k / 8)];
        for (int r = 0; r < R; ++r)
            convert(x + r * n + first * k, tmp + r * count, count * k);
        for (int i = 0; i < count; ++i)
            ::new (p + first + i) Packed;
        if constexpr (q8) {
            qwen_packed8::pack<R>(count, p + first, tmp);
        } else {
            for (int i = 0; i < count; ++i) {
                if constexpr (q4) {
                    qwen_multi4::prepare(p[first + i], 0, tmp[i], tmp[i + count]);
                    if constexpr (R > 2)
                        qwen_multi4::prepare(p[first + i], 1, tmp[i + 2 * count], tmp[i + (R - 1) * count]);
                } else {
                    qwen_packed5::prepare(p[first + i], tmp + i, count, R);
                }
            }
        }
    }
    // Splitting the small projections into 32 tasks increases the cost
    // of shared counters. Keep dynamic load balancing for wide matrices.
    const int chunks = cols <= 2048 ? 8 : 32;
    const int step = chunks == 8 ? width : 32;
    const int units = cols / step;
    if (chunks > 8 && id == 0) ggml_threadpool_chunk_set(params->threadpool, 8);
    qwen_team_sync(params);
    int task = id;
    do {
        const int begin = (units * task / chunks) * step;
        const int len = (units * (task + 1) / chunks) * step - begin;
        const char *weight = w + stride * begin;
        if constexpr (q8)
            qwen_packed8::execute<R>(n, out + begin, cols, weight, p, len);
        else if constexpr (q4)
            qwen_multi4::execute<R>(n, out + begin, cols, weight, p, len);
        else if constexpr (third)
            qwen_third5::execute(n, out + begin, cols, weight, p, len);
        else
            qwen_packed5::execute<(R + 1) / 2>(n, out + begin, cols, weight, p, len, R);
        if (chunks == 8) break;
        task = ggml_threadpool_chunk_add(params->threadpool, 1);
    } while (task < chunks);
    return true;
}
} // namespace qwen_stream
