#ifndef QWEN_TEST_METAL_CAPTURE_H
#define QWEN_TEST_METAL_CAPTURE_H
#include "Depth.h"
#ifdef __cplusplus
extern "C" {
#endif

// Borrowed until the single test model is unloaded. No files contain weights.
const void *qwen_output_data(int field);
int qwen_output_count(void);
void qwen_output_tail(int first, const void *inputs, float *out);
#ifdef __cplusplus
}
#endif
#endif
