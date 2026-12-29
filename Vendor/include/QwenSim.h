#pragma once
#include <TargetConditionals.h>
#if TARGET_OS_SIMULATOR || defined(QWEN_IOS_FAST)
#include "llama.h"
#ifdef __cplusplus
extern "C" {
#endif
// The caller owns the llama sampler. Pass the app's Qwen4 top-k(20),
// top-p, temp, dist chain without a penalties stage. One state per reply.
// Reset this history for each reply. A zero mask always keeps the full head.
struct qwen_sim_history { float importance[60]; };
uint64_t qwen_sim_track(struct qwen_sim_history *history, const float *scores, int32_t vocab, int32_t count);
int32_t qwen_sim_draft_decode(struct llama_context *ctx, struct llama_batch_ext *batch, uint64_t mask);

struct qwen_sim_state;
struct qwen_sim_state * qwen_sim_create(int32_t vocab);
void qwen_sim_free(struct qwen_sim_state * state);
llama_token qwen_sim_sample(struct qwen_sim_state * state, struct llama_sampler * chain, const float * logits);
llama_token qwen_sim_greedy(const float * logits, int32_t vocab);
#ifdef __cplusplus
}
#endif
#endif
