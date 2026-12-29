#include "WorkerStop.h"

void qwen_worker_stop(uint8_t *flag) {
    __atomic_store_n(flag, 1, __ATOMIC_RELEASE);
}

bool qwen_worker_stopped(void *flag) {
    return flag && __atomic_load_n((uint8_t *)flag, __ATOMIC_ACQUIRE) != 0;
}
