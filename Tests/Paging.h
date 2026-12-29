#ifndef QWEN_TEST_PAGING_H
#define QWEN_TEST_PAGING_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_threadpool;
struct qwen_paging_stats {
    uint64_t mode, graphs, positions, active, jobs, unique, proposed, hits, issued, useful;
    uint64_t pages, failures, ready, faults, pageins, completed, drained_us, active_rows;
};
struct qwen_paging_stats qwen_paging_read(const struct ggml_threadpool *pool);
#ifdef __cplusplus
}
#endif
#endif
