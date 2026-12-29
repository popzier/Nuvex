#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct llama_context;
struct ggml_threadpool;
struct qwen_dflash;

// All pointers are borrowed for the duration of the result callback.
// Counts include end marker proposals. The emitted token IDs exclude them.
typedef struct qwen_dflash_result {
    int32_t tokenCount;
    int32_t depth;
    int32_t draftCalls;  // total proposed tokens, not draft forward passes
    int32_t targetCalls;
    int32_t accepted;
    const int32_t * tokens;
    const int32_t * proposedByDepth;
    const int32_t * acceptedByDepth;
    const int32_t * rollbacks;       // index = number of rejected tokens - 1
    const int32_t * verifiedBatches; // depth + 1 bins, index = proposal count
    double draftSeconds;
    double verifySeconds;
    double firstTokenSeconds;
    double decodeSeconds;
    double totalSeconds;
} qwen_dflash_result;

typedef void (*qwen_dflash_callback)(void * user, const qwen_dflash_result * result);

struct qwen_dflash * qwen_dflash_load(const char * path);
void qwen_dflash_free(struct qwen_dflash * handle);
const char * qwen_dflash_error(void);

// Supply a fresh empty target context for one sequence. Execute synchronously.
// Returns 0 after one callback, or a nonzero status with qwen_dflash_error().
int32_t qwen_dflash_run(struct qwen_dflash * handle, struct llama_context * target,
                        const int32_t * prompt, int32_t n_prompt, int32_t limit,
                        int32_t depth, int32_t threads, void * user,
                        qwen_dflash_callback on_result);

// Borrow the target's worker pool for this call. Both contexts run serially.
// The caller owns the pool and must keep it alive until the function returns.
int32_t qwen_dflash_run_with_pool(struct qwen_dflash * handle, struct llama_context * target,
                                 const int32_t * prompt, int32_t n_prompt, int32_t limit,
                                 int32_t depth, int32_t threads, struct ggml_threadpool * pool,
                                 void * user, qwen_dflash_callback on_result);

#ifdef __cplusplus
}
#endif
