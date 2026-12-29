#pragma once
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_compute_params;
void qwen_team_sync(const struct ggml_compute_params *params);
#ifdef __cplusplus
}
#endif
