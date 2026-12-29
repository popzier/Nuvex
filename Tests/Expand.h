#pragma once
#include "Depth.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// One immutable model per pool. Configure, select, inspect and release only
// after synchronization. Budget in MiB covers the pool and its metadata.
struct qwen_expand_stats {
    uint64_t bytes, occupied, batches, lookups, hits, packs, evictions, resets;
};
bool qwen_expand_configure(struct ggml_threadpool *pool, int mib, int planes, int threshold);
bool qwen_expand_configure_purgeable(struct ggml_threadpool *pool, int mib, int planes, int threshold);
// Suspend before allowing the OS to reclaim any packed data. Force discard
// affects just this allocation and is used to exercise the empty path.
bool qwen_expand_suspend(struct ggml_threadpool *pool, bool force_discard);
// Returns 1 for intact data, 0 if the cache had to be cleared, -1 on error.
int qwen_expand_resume(struct ggml_threadpool *pool);
void qwen_expand_select(struct ggml_threadpool *pool, bool enabled);
struct qwen_expand_stats qwen_expand_read(const struct ggml_threadpool *pool);
bool qwen_expand_release(struct ggml_threadpool *pool);

#ifdef __cplusplus
}
#endif
