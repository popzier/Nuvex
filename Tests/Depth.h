#ifndef QWEN_SIM_DEPTH_H
#define QWEN_SIM_DEPTH_H
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_threadpool;
// Set only between synchronized graphs. The setting belongs to one engine.
void qwen_depth_enable(struct ggml_threadpool *pool, bool enabled);
bool qwen_depth_enabled(const struct ggml_threadpool *pool);
// The optional wide build authorizes only the main graph's current batch.
void qwen_wide_set(struct ggml_threadpool *pool, int width);
bool qwen_wide_enabled(const struct ggml_threadpool *pool, int width);
// For the two isolated graph tests that create a new pool for each call.
void qwen_depth_test_graphs(bool enabled);
#ifdef __cplusplus
}
#endif
#endif
