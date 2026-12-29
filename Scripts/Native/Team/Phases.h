#pragma once
// A single writer owns each counter. Spacing them by 128 bytes prevents
// sharing even when ggml's pool happens to be aligned only to 64 bytes.
#include <stdatomic.h>
#include <stdint.h>
struct qwen_phase {
    atomic_uint value;
    char padding[128-sizeof(atomic_uint)];
};
_Static_assert(sizeof(struct qwen_phase) == 128 && sizeof(unsigned) == 4, "phase layout");

static inline void qwen_phase_init(struct qwen_phase phase[8], unsigned initial) {
    for (int i=0; i<8; ++i) atomic_init(&phase[i].value, initial);
}

// No worker can get more than one phase ahead of a waiting peer. In
// particular we must accept t+1 while waiting for t, including across
// wraparound. Each load that passed the previous phase is sequenced before
// this poll, so atomic coherence excludes older observations. The acquire
// fence after the successful sweep pairs with every observed release.
static inline void qwen_phase_wait(struct qwen_phase phase[8], int worker) {
    atomic_uint *own = &phase[worker].value;
    const unsigned target = atomic_load_explicit(own, memory_order_relaxed) + 1u;
    atomic_store_explicit(own, target, memory_order_release);
    for (;;) {
        unsigned behind = 0;
#pragma clang loop unroll(full)
        for (int i=0; i<8; ++i) {
            behind |= atomic_load_explicit(&phase[i].value, memory_order_relaxed) - target;
        }
        if (!(behind & 0x80000000u)) break;
        __asm__ volatile("yield" ::: "memory");
    }
    atomic_thread_fence(memory_order_acquire);
}
