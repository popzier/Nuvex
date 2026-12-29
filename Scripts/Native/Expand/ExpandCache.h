#pragma once
// Experimental simulator cache for one synchronized pool. Inserted after
// struct ggml_threadpool, before the expert graph dispatcher.
#include "Expand.h"
#include <mach/mach.h>
#include <mach/vm_purgable.h>
#include <sys/mman.h>
#include <unistd.h>

enum {
#if defined(QWEN_FOLD)
    QWEN_BANKS = 24, QWEN_EXPERTS = 256, QWEN_TILE_BYTES = 512*76,
    QWEN_MATRIX_BYTES = 4096*76
#else
    QWEN_BANKS = 40, QWEN_EXPERTS = 256, QWEN_TILE_BYTES = 512*144,
    QWEN_MATRIX_BYTES = 4096*144
#endif
};
struct qwen_bank {
    const void *weight, *up;
    enum ggml_type type;
    int used;
    uint32_t clock, last[QWEN_EXPERTS];
    uint16_t freq[QWEN_EXPERTS];
    int16_t slot[QWEN_EXPERTS], key[QWEN_EXPERTS];
};
struct qwen_fill {
    char *entry;
    bool pack;
};
struct qwen_expansion {
    struct qwen_expand_stats totals;
    struct qwen_bank layer[QWEN_BANKS][2];
    // Worker zero resolves the current node before the quantization barrier.
    struct qwen_fill jobs[QWEN_EXPERTS];
    int capacity, planes, threshold;
    bool enabled, purgeable, suspended;
    size_t metadata;
    char *arena;
};

bool qwen_expand_release(struct ggml_threadpool *pool) {
    struct qwen_expansion *c = pool->expansion;
    if (!c) return true;
    if (c->purgeable && c->arena) {
        if (vm_deallocate(mach_task_self(), (vm_address_t)c->arena,
                          c->totals.bytes - c->metadata) != KERN_SUCCESS) return false;
        c->arena = NULL;
        c->enabled = false;
        c->suspended = true;
    }
    if (munmap(c, c->purgeable ? c->metadata : c->totals.bytes)) return false;
    pool->expansion = NULL;
    return true;
}

static bool qwen_expand_alloc(struct ggml_threadpool *pool, int mib, int planes, int threshold,
                              bool purgeable) {
    if (!pool || pool->expansion || mib < 1 || mib > 2048 || planes < 1 || planes > 3 ||
        threshold < 1 || threshold > 128) return false;
#if defined(QWEN_FOLD)
    if (planes != 1) return false;
#endif
    const long size = sysconf(_SC_PAGESIZE);
    if (size <= 0) return false;
    const size_t page = (size_t)size;
    const size_t metadata = (sizeof(struct qwen_expansion) + page-1) / page * page;
    const size_t limit = (size_t)mib << 20;
    const int count = (planes & 1 ? 2 : 0) + (planes & 2 ? 1 : 0);
    const size_t unit = count * QWEN_MATRIX_BYTES;
    if (limit < metadata + QWEN_BANKS * unit) return false;
    const size_t capacity = (limit-metadata)/unit;
    const size_t bytes = metadata + capacity*unit;
    if (capacity > QWEN_BANKS * QWEN_EXPERTS || bytes % page) return false;
    void *ptr = mmap(NULL, purgeable ? metadata : bytes, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED) return false;
    struct qwen_expansion *c = ptr;
    c->arena = (char *)ptr + metadata;
    c->purgeable = purgeable;
    c->metadata = metadata;
    if (purgeable) {
        vm_address_t addr = 0;
        if (vm_allocate(mach_task_self(), &addr, bytes-metadata,
                        VM_FLAGS_ANYWHERE | VM_FLAGS_PURGABLE) != KERN_SUCCESS) {
            munmap(ptr, metadata);
            return false;
        }
        c->arena = (char *)addr;
    }
    c->totals.bytes = bytes;
    c->capacity = (int)capacity;
    c->threshold = threshold;
    c->planes = planes;
    pool->expansion = c;
    return true;
}

bool qwen_expand_configure(struct ggml_threadpool *pool, int mib, int planes, int threshold) {
    return qwen_expand_alloc(pool, mib, planes, threshold, false);
}

bool qwen_expand_configure_purgeable(struct ggml_threadpool *pool, int mib, int planes, int threshold) {
    return qwen_expand_alloc(pool, mib, planes, threshold, true);
}

bool qwen_expand_suspend(struct ggml_threadpool *pool, bool force_discard) {
    struct qwen_expansion *c = pool->expansion;
    if (!c || !c->purgeable || c->suspended || c->enabled) return false;
    int state = force_discard ? VM_PURGABLE_EMPTY : VM_PURGABLE_VOLATILE;
    if (vm_purgable_control(mach_task_self(), (vm_address_t)c->arena,
                            VM_PURGABLE_SET_STATE, &state) != KERN_SUCCESS) return false;
    c->suspended = true;
    return true;
}

int qwen_expand_resume(struct ggml_threadpool *pool) {
    struct qwen_expansion *c = pool->expansion;
    if (!c || !c->purgeable || !c->suspended || !c->arena) return -1;
    int state = VM_PURGABLE_NONVOLATILE;
    if (vm_purgable_control(mach_task_self(), (vm_address_t)c->arena,
                            VM_PURGABLE_SET_STATE, &state) != KERN_SUCCESS) return -1;
    c->suspended = false;
    if ((state & VM_PURGABLE_STATE_MASK) == VM_PURGABLE_VOLATILE) return 1;
    // Only the arena is purgeable. No stale slot survives an empty return.
    memset(c->layer, 0, sizeof(c->layer));
    memset(c->jobs, 0, sizeof(c->jobs));
    c->totals.occupied = 0;
    ++c->totals.resets;
    return 0;
}

void qwen_expand_select(struct ggml_threadpool *pool, bool enabled) {
    if (pool->expansion) pool->expansion->enabled = enabled && !pool->expansion->suspended;
}

struct qwen_expand_stats qwen_expand_read(const struct ggml_threadpool *pool) {
    const struct qwen_expansion *c = pool->expansion;
    return c ? c->totals : (struct qwen_expand_stats){0};
}
