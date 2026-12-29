#ifndef QWEN_WORKER_STOP_H
#define QWEN_WORKER_STOP_H
#include "Depth.h"
#include "Paging.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Owned by one StopSignal. Prepared before the graph and kept alive until
// both contexts have detached their callback. It is never reused or reset.
void qwen_worker_stop(uint8_t *flag);
bool qwen_worker_stopped(void *flag);
#ifdef __cplusplus
}
#endif
#endif
