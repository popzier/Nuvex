#pragma once
// iOS Simulator only. The backend runs each graph synchronously. One
// controller belongs to one pool for the duration of one assistant reply.
#include "Paging.h"
#include "Rank.h"
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <Accelerate/Accelerate.h>

enum { QP_LAYERS = 40, QP_WIDTH = 2048, QP_EXPERTS = 256, QP_ROWS = 4 };
enum { QP_OFF, QP_RANK, QP_HINT, QP_TOUCH, QP_AUTO, QP_DOWN };
struct qp_bank { uintptr_t address; size_t stride; };
struct qp_job {
    // Set by worker 0 or the coordinator before dispatch. Only full pages
    // of immutable weights may be read from the model in the background.
    struct qp_bank weight[3];
    const float *router;
    int layer, mode, rows;
    size_t page;
    float input[QP_ROWS * QP_WIDTH], error[QP_EXPERTS];
    atomic_bool expired;
    // Written by the queue. The coordinator waits before reading them.
    int order[32], n, issued, pages, failures;
    uint64_t ready, finished;
    float predicted[QP_EXPERTS];
    // Main graph only. The first row is committed even when all proposals
    // are rejected. Never feed unconfirmed rows into the next correction.
    float actual[QP_EXPERTS];
    uint64_t wanted[4], deadline;
    int start, softmax, gate, down;
};
struct qwen_pager {
    struct qwen_paging_stats stats;
    dispatch_queue_t queue;
    size_t page;
    int window, layer, rows, enabled, started;
    task_events_info_data_t before;
    struct qp_job jobs[QP_LAYERS];
};

static bool qp_events(task_events_info_data_t *v) {
    mach_msg_type_number_t n = TASK_EVENTS_INFO_COUNT;
    return task_info(mach_task_self(), TASK_EVENTS_INFO, (task_info_t)v, &n) == KERN_SUCCESS;
}
static void qp_nop(void *arg) { (void)arg; }
static void qp_stop(struct ggml_threadpool *pool) {
    struct qwen_pager *p = pool->pager;
    if (!p) return;
    if (p->queue) {
        dispatch_sync_f(p->queue, NULL, qp_nop);
        dispatch_release(p->queue);
    }
    pool->pager = NULL;
    free(p);
}
static void qp_enable(struct ggml_threadpool *pool, bool on) {
    qp_stop(pool);
    if (!on || pool->n_threads != 8) return;
    const char *policy = getenv("QWEN_PAGING");
    if (!policy) policy = QWEN_PAGING_DEFAULT;
    const char *names[] = {"off", "rank", "hint", "touch", "auto", "down"};
    int mode = 0;
    while (mode <= QP_DOWN && strcmp(names[mode], policy)) ++mode;
    const long page = sysconf(_SC_PAGESIZE);
    if (mode > QP_DOWN || page <= 0 || (page & (page - 1))) return;
    struct qwen_pager *p = calloc(1, sizeof(*p));
    if (!p) return;
    p->page = (size_t)page;
    p->stats.mode = mode;
    if (mode) {
        p->queue = dispatch_queue_create("local.qwen.multi.prefetch", DISPATCH_QUEUE_SERIAL);
        if (!p->queue) { free(p); return; }
        for (int l = 0; l < QP_LAYERS; ++l) atomic_init(&p->jobs[l].expired, false);
    }
    pool->pager = p;
}
struct qwen_paging_stats qwen_paging_read(const struct ggml_threadpool *pool) {
    return pool && pool->pager ? pool->pager->stats : (struct qwen_paging_stats){0};
}

static bool qp_weight(const struct ggml_tensor *w) {
    if (!w || !w->buffer || !w->data || w->view_src || w->op != GGML_OP_NONE ||
        !ggml_is_contiguous(w) || !ggml_backend_buffer_is_host(w->buffer) ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    const uintptr_t base = (uintptr_t)ggml_backend_buffer_get_base(w->buffer);
    const uintptr_t ptr = (uintptr_t)w->data;
    const size_t size = ggml_backend_buffer_get_size(w->buffer), len = ggml_nbytes(w);
    return ptr >= base && len <= size && ptr - base <= size - len && ptr <= UINTPTR_MAX - len;
}
static bool qp_matrix(const struct ggml_tensor *t, int width, int rows) {
    return t && t->data && t->type == GGML_TYPE_F32 && t->ne[0] == width && t->ne[1] == rows &&
           t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
}
static bool qp_named(const struct ggml_tensor *t, const char *prefix, int layer) {
    size_t n = strlen(prefix);
    return !strncmp(t->name, prefix, n) && atoi(t->name + n) == layer;
}
// A graph's storage can be reused across different shapes. Bind by validated
// graph structure on every active call, never cache node addresses across calls.
static bool qp_bind(struct qwen_pager *p, const struct ggml_cgraph *g) {
    int l = 0, rows = p->rows;
    for (int i = 0; i + 4 < g->n_nodes && l < QP_LAYERS; ++i) {
        const struct ggml_tensor *r = g->nodes[i];
        if (r->op != GGML_OP_MUL_MAT || !qp_named(r, "ffn_moe_logits-", l)) continue;
        const struct ggml_tensor *s = g->nodes[i+1];
        const struct ggml_tensor *w = r->src[0];
        if (!qp_matrix(r, 256, rows) || !qp_matrix(r->src[1], 2048, rows) ||
            !qp_matrix(w, 2048, 256) || !qp_weight(w) ||
            s->op != GGML_OP_SOFT_MAX || s->src[0] != r || s->src[1] || !qp_matrix(s, 256, rows) ||
            (s->data != r->data && (uintptr_t)s->data < (uintptr_t)r->data + ggml_nbytes(r) &&
                                  (uintptr_t)r->data < (uintptr_t)s->data + ggml_nbytes(s))) return false;
        struct qp_job *j = &p->jobs[l];
        j->start = i;
        j->softmax = i+1;
        j->router = w->data;
        while (++i + 3 < g->n_nodes && g->nodes[i]->op != GGML_OP_MUL_MAT_ID) {}
        if (i + 3 >= g->n_nodes) return false;
        const int offsets[] = {0, 1, 3};
        const char *names[] = {"ffn_moe_gate-", "ffn_moe_up-", "ffn_moe_down-"};
        const struct ggml_tensor *ids = g->nodes[i]->src[2];
        if (!ids || !ids->data || ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 || ids->ne[1] != rows ||
            ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != 4 || ids->nb[1] < 32) return false;
        for (int m = 0; m < 3; ++m) {
            const struct ggml_tensor *op = g->nodes[i + offsets[m]], *bank = op->src[0];
            if (op->op != GGML_OP_MUL_MAT_ID || !qp_named(op, names[m], l) || op->src[2] != ids ||
                !qp_weight(bank) || bank->ne[2] != 256 || bank->ne[3] != 1 ||
                bank->ne[0] != (m == 2 ? 512 : 2048) || bank->ne[1] != (m == 2 ? 2048 : 512) ||
                bank->nb[2] != ggml_nbytes(bank) / 256 || bank->nb[2] > 524288) return false;
            j->weight[m] = (struct qp_bank){(uintptr_t)bank->data, bank->nb[2]};
        }
        j->gate = i;
        j->down = i + 3;
        j->mode = (int)p->stats.mode;
        j->layer = l++;
        j->page = p->page;
        j->rows = rows;
        j->ready = j->deadline = j->finished = 0;
        j->n = j->issued = j->pages = j->failures = 0;
        atomic_store_explicit(&j->expired, false, memory_order_relaxed);
        i += 3;
    }
    return l == QP_LAYERS;
}
static void qp_start(struct qwen_pager *p, const struct ggml_cgraph *g, const struct ggml_cplan *plan) {
    if (!p) return;
    p->rows = p->enabled = p->started = p->layer = 0;
    if (g->n_nodes < 2000 || plan->n_threads != 8 || plan->use_ref) return;
    // Skip auxiliary MTP graphs. Only an enabled main-model decode may enter.
    for (int i = 0; i < g->n_nodes; ++i) {
        const struct ggml_tensor *t = g->nodes[i];
        if (t->op == GGML_OP_MUL_MAT_ID && qp_named(t, "ffn_moe_gate-", 0)) {
            if (t->ne[2] > 0 && t->ne[2] <= QP_ROWS) p->rows = (int)t->ne[2];
            break;
        }
    }
    if (!p->rows || !qp_events(&p->before)) { p->rows = 0; return; }
    if (p->stats.mode == QP_OFF || (p->stats.mode == QP_AUTO && !p->window)) return;
    p->enabled = qp_bind(p, g);
    if (!p->enabled) ++p->stats.failures;
}

static inline bool qp_expired(const struct qp_job *j) {
    return atomic_load_explicit(&j->expired, memory_order_relaxed);
}
static void qp_work(void *context) {
    struct qp_job *j = context;
    if (j->mode != QP_DOWN) {
        float scores[QP_ROWS * QP_EXPERTS];
        // W is row-major [256,2048]. Use each row of the current layer's
        // router input to approximate the next layer's expert scores.
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, j->rows, 256, 2048,
                    1.f, j->input, 2048, j->router, 2048, 0.f, scores, 256);
        memcpy(j->predicted, scores, sizeof(j->predicted));
        const float decay = j->layer % 4 == 3 ? 0.75f : 0.5f;
        for (int r = 0; r < j->rows; ++r)
            for (int k = 0; k < 256; ++k) scores[256*r+k] += decay * j->error[k];
        j->n = qwen_rank_experts(scores, j->rows, 2*j->rows, j->order);
    }
    j->ready = mach_absolute_time();
    if (j->mode == QP_RANK) return;
    for (int i = 0; i < j->n; ++i) {
        for (int m = j->mode == QP_DOWN ? 2 : 0; m < 3; ++m) {
            if (qp_expired(j)) return;
            const struct qp_bank w = j->weight[m];
            const uintptr_t a = w.address + w.stride * j->order[i];
            const uintptr_t end = (a + w.stride) & ~(j->page-1);
            const uintptr_t begin = a + ((-a) & (j->page - 1));
            if (end <= begin) continue;
            if (j->mode == QP_TOUCH) {
                for (uintptr_t address = begin; address < end; address += j->page) {
                    if (qp_expired(j)) return;
                    (void)*(const volatile unsigned char *)address;
                    ++j->pages;
                }
            } else if (madvise((void *)begin, end - begin, MADV_WILLNEED) == 0) {
                j->pages += (int)((end - begin)/j->page);
            } else {
                ++j->failures;
                return;
            }
        }
        ++j->issued;
    }
    j->finished = mach_absolute_time();
}
static inline void qp_node(struct qwen_pager *p, int i, const struct ggml_tensor *t) {
    if (p->layer >= QP_LAYERS) return;
    struct qp_job *j = &p->jobs[p->layer];
    if (i == j->start && j->mode != QP_DOWN && p->layer+1 < QP_LAYERS) {
        struct qp_job *next = j + 1;
        memcpy(next->input, t->src[1]->data, j->rows * QP_WIDTH * sizeof(float));
        ++p->started;
        dispatch_async_f(p->queue, next, qp_work);
    } else if (i == j->softmax && j->mode != QP_DOWN && p->layer) {
        // Worker 0 owns row zero of the contiguous CPU softmax, including
        // when ggml reuses logits for the output. No other row is copied.
        memcpy(j->actual, t->src[0]->data, sizeof(j->actual));
    } else if (i == j->gate) {
        if (j->mode != QP_DOWN) {
            if (!p->layer) return;
            j->deadline = mach_absolute_time();
            atomic_store_explicit(&j->expired, true, memory_order_relaxed);
        }
        memset(j->wanted, 0, sizeof(j->wanted));
        const struct ggml_tensor *ids = t->src[2];
        for (int r = 0; r < j->rows; ++r) {
            const char *line = (const char *)ids->data + r * ids->nb[1];
            for (int col = 0; col < 8; ++col) {
                int32_t id;
                memcpy(&id, line + 4 * col, sizeof(id));
                if ((uint32_t)id >= 256) continue;
                const uint64_t bit = UINT64_C(1) << (id & 63);
                if (j->wanted[id / 64] & bit) continue;
                j->wanted[id / 64] |= bit;
                if (j->mode == QP_DOWN) j->order[j->n++] = id;
            }
        }
        if (j->mode == QP_DOWN) {
            ++p->started;
            dispatch_async_f(p->queue, j, qp_work);
        }
    } else if (i == j->down) {
        if (j->mode == QP_DOWN) {
            j->deadline = mach_absolute_time();
            atomic_store_explicit(&j->expired, true, memory_order_relaxed);
        }
        ++p->layer;
    }
}

// Called after the graph's final worker barrier, including every abort path.
// No background references survive a call, including temporary CPU graphs.
static void qp_end(struct qwen_pager *p, enum ggml_status rc) {
    if (!p || !p->rows) return;
    struct qwen_paging_stats *s = &p->stats;
    if (p->started) {
        if (rc != GGML_STATUS_SUCCESS || p->layer != QP_LAYERS)
            for (int l=0; l<QP_LAYERS; ++l)
                atomic_store_explicit(&p->jobs[l].expired, true, memory_order_relaxed);
        const uint64_t begin = mach_absolute_time();
        dispatch_sync_f(p->queue, NULL, qp_nop);
        mach_timebase_info_data_t info;
        mach_timebase_info(&info);
        s->drained_us += (mach_absolute_time() - begin) * info.numer / info.denom / 1000;
    }
    if (rc != GGML_STATUS_SUCCESS) return;
    task_events_info_data_t after;
    if (qp_events(&after)) {
        const uint32_t reads = (uint32_t)after.pageins - (uint32_t)p->before.pageins;
        s->faults += (uint32_t)after.faults - (uint32_t)p->before.faults;
        s->pageins += reads;
        // A short rolling window avoids repeatedly hinting already hot pages.
        p->window = reads >= 32 ? 4 : p->window > 0 ? p->window-1 : 0;
    } else ++s->failures;
    ++s->graphs;
    s->positions += p->rows;
    if (!p->enabled) {
        if (s->mode == QP_AUTO && p->window)
            for (int l=1; l<QP_LAYERS; ++l) memset(p->jobs[l].error, 0, sizeof(p->jobs[l].error));
        return;
    }
    const int first = s->mode == QP_DOWN ? 0 : 1;
    if (p->layer != QP_LAYERS || p->started != QP_LAYERS-first) { ++s->failures; return; }
    ++s->active;
    s->active_rows += p->rows;
    s->jobs += p->started;
    for (int l = first; l < QP_LAYERS; ++l) {
        struct qp_job *j = &p->jobs[l];
        if (s->mode != QP_DOWN)
            for (int i = 0; i < QP_EXPERTS; ++i) j->error[i] = j->actual[i] - j->predicted[i];
        for (int k = 0; k < 4; ++k) s->unique += __builtin_popcountll(j->wanted[k]);
        for (int i = 0; i < j->n; ++i) {
            const int id = j->order[i];
            const int hit = (int)((j->wanted[id / 64] >> (id & 63)) & 1);
            s->hits += hit;
            if (i < j->issued) s->useful += hit;
        }
        s->proposed += j->n;
        s->issued += j->issued;
        s->pages += j->pages;
        s->failures += j->failures;
        s->ready += j->ready && j->ready < j->deadline;
        s->completed += j->finished && j->finished < j->deadline;
    }
}
