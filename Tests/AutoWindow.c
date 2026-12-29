// Standalone macOS C test. Run from the repository with Scripts/check-paging.sh.
// No model, GGML library, pager I/O, graph execution or simulator needed.
// Include the production controller unchanged. Only the Mach event source
// and GGML storage queries are faked. No synthetic weight data is read.
#include <assert.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <dispatch/dispatch.h>
#include <Accelerate/Accelerate.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "ggml-cpu.h"
#include "ggml-impl.h"

struct ggml_threadpool { int n_threads; struct qwen_pager *pager; };
static uint32_t sample_pageins = INT32_MAX - 8u, sample_faults = 1;
static unsigned samples;
static kern_return_t fake_events(task_info_t output, mach_msg_type_number_t *count) {
    assert(*count == TASK_EVENTS_INFO_COUNT);
    task_events_info_data_t value = {0};
    value.pageins = (integer_t) sample_pageins;
    value.faults = (integer_t) sample_faults;
    memcpy(output, &value, sizeof value);
    samples++;
    return KERN_SUCCESS;
}

// Synthetic metadata has no backing storage. The buffer query stubs are
// only used for qp_bind's shape/range tests. Never dispatch qp_node/qp_work.
static float placeholder;
#define task_info(task,flavor,out,count) fake_events((out),(count))
#define ggml_is_contiguous(t) ((t)->nb[0] == 4)
#define ggml_nbytes(t) ((t)->nb[3])
#define ggml_backend_buffer_get_usage(b) GGML_BACKEND_BUFFER_USAGE_WEIGHTS
#define ggml_backend_buffer_is_host(b) true
#define ggml_backend_buffer_get_base(b) ((void *)&placeholder)
#define ggml_backend_buffer_get_size(b) ((size_t)128 << 20)
#define QWEN_PAGING_DEFAULT "off"
#include "ReadAhead.h"
#undef task_info

static struct ggml_threadpool pool = { .n_threads = 8 };
static struct ggml_cplan plan = { .n_threads = 8 };
static struct ggml_tensor layer_nodes[QP_LAYERS][6], inputs[5];
static struct ggml_tensor *nodes[2000];
static struct ggml_cgraph graph = { .size = 2000, .n_nodes = 2000, .nodes = nodes };

static void matrix(struct ggml_tensor *t, int x, int y, size_t bank_stride) {
    *t = (struct ggml_tensor) {
        .type = GGML_TYPE_F32, .op = GGML_OP_NONE, .data = &placeholder,
        .buffer = (struct ggml_backend_buffer *)(void *)&placeholder,
        .ne = {x, y, bank_stride ? 256 : 1, 1},
        .nb = {4, 4u*x, bank_stride, bank_stride ? bank_stride*256 : 4u*x*y}
    };
}

static void graph_rows(int rows) {
    matrix(&inputs[0], 2048, 256, 0);
    matrix(&inputs[1], 2048, rows, 0);
    matrix(&inputs[2], 8, rows, 0);
    inputs[2].type = GGML_TYPE_I32;
    matrix(&inputs[3], 2048, 512, 204800);
    matrix(&inputs[4], 512, 2048, 270336);
    for (int l = 0; l < QP_LAYERS; l++) {
        struct ggml_tensor *v = layer_nodes[l];
        for (int k = 0; k < 6; k++) nodes[6*l+k] = &v[k];
        matrix(&v[0], 256, rows, 0);
        v[0].op = GGML_OP_MUL_MAT;
        v[0].src[0] = &inputs[0];
        v[0].src[1] = &inputs[1];
        snprintf(v[0].name, sizeof v[0].name, "ffn_moe_logits-%d", l);
        matrix(&v[1], 256, rows, 0);
        v[1].op = GGML_OP_SOFT_MAX;
        v[1].src[0] = v;
        for (int k = 2; k < 6; k++) {
            if (k == 4) continue;
            v[k].op = GGML_OP_MUL_MAT_ID;
            v[k].src[0] = &inputs[k==5 ? 4 : 3];
            v[k].src[2] = &inputs[2];
            v[k].ne[2] = rows;
            snprintf(v[k].name, sizeof v[k].name, "ffn_moe_%s-%d",
                     k == 2 ? "gate" : k == 3 ? "up" : "down", l);
        }
    }
    for (int i=6*QP_LAYERS; i<2000; i++) nodes[i] = &layer_nodes[0][4];
}

// Expectations are literals at the call sites. Both the decision and the
// counter/window transitions come from qp_start and qp_end, respectively.
static void batch(int rows, unsigned reads, int active, int window) {
    struct qwen_pager *p = pool.pager;
    struct qwen_paging_stats old = qwen_paging_read(&pool);
    unsigned start = samples;
    graph_rows(rows);
    qp_start(p, &graph, &plan);
    assert(p->rows == rows && p->enabled == active && samples == start + 1);
    // Emulate worker completion. No synthetic tensor is ever evaluated.
    if (p->enabled) {
        assert(p->jobs[1].mode == QP_AUTO && p->jobs[39].rows == rows);
        p->started = QP_LAYERS - 1;
        p->layer = QP_LAYERS;
        p->jobs[1].actual[0] = 7;
        p->jobs[1].predicted[0] = 3;
    }
    sample_pageins += reads;
    sample_faults += 500;  // many faults alone must not turn prefetch on
    qp_end(p, GGML_STATUS_SUCCESS);
    assert(samples == start + 2 && p->window == window);
    struct qwen_paging_stats s = qwen_paging_read(&pool);
    assert(s.mode == QP_AUTO && !s.failures);
    assert(s.graphs == old.graphs+1 && s.positions == old.positions+rows);
    assert(s.active == old.active+active && s.active_rows == old.active_rows+active*rows);
    assert(s.jobs == old.jobs+active*(QP_LAYERS-1));
    assert(s.pageins == old.pageins+reads && s.faults == old.faults+500);
    if (active) assert(p->jobs[1].error[0] == 4);
    if (!active && window) assert(p->jobs[1].error[0] == 0);
}

static void ignored(void) {
    struct qwen_pager *p = pool.pager;
    unsigned start = samples;
    uint64_t graphs = p->stats.graphs;
    int prior = p->window;
    qp_start(p, &graph, &plan);
    assert(!p->enabled && !p->rows);
    qp_end(p, GGML_STATUS_SUCCESS);
    assert(p->window == prior && p->stats.graphs == graphs && samples == start);
}

int main(void) {
    assert(setenv("QWEN_PAGING", "auto", 1) == 0);
    qp_enable(&pool, true);
    assert(pool.pager && !pool.pager->window);
    batch(4, 0, 0, 0);
    batch(1, 31, 0, 0);               // cross signed task counter boundary
    batch(2, 32, 0, 4);               // trigger only after this graph
    batch(4, 0, 1, 3);
    graph.n_nodes = 100; ignored(); graph.n_nodes = 2000;
    plan.n_threads = 4; ignored(); plan.n_threads = 8;
    plan.use_ref = true; ignored(); plan.use_ref = false;
    graph_rows(5); ignored();
    graph_rows(3);
    const unsigned old = samples;
    qp_start(pool.pager, &graph, &plan);
    assert(pool.pager->enabled);
    sample_pageins += 100;             // aborted graph must not re-arm
    qp_end(pool.pager, GGML_STATUS_ABORTED);
    assert(pool.pager->window == 3 && pool.pager->stats.graphs == 4 && samples == old+1);
    batch(3, 31, 1, 2);
    batch(1, 0, 1, 1);
    batch(2, 0, 1, 0);                 // fourth successful eligible batch
    assert(pool.pager->stats.active == 4);
    batch(2, 0, 0, 0);
    sample_pageins = UINT32_MAX - 8u;   // wrap the 32-bit cumulative count
    batch(1, 33, 0, 4);                // re-arm and clear stale correction
    batch(4, 0, 1, 3);
    batch(2, 32, 1, 4);                // renew while active
    batch(1, 0, 1, 3);
    batch(1, 0, 1, 2);
    batch(1, 0, 1, 1);
    batch(1, 0, 1, 0);
    batch(1, 0, 0, 0);
    batch(1, 32, 0, 4);
    qp_enable(&pool, false);
    assert(!pool.pager);
    qp_enable(&pool, true);
    assert(pool.pager && !pool.pager->window && pool.pager->stats.graphs == 0);
    batch(4, 0, 0, 0);
    qp_stop(&pool);
    assert(!pool.pager);
    puts("QWEN_PAGING=auto passed threshold, 4-batch window, exclusions, abort, re-arm, wrap, reset");
}
