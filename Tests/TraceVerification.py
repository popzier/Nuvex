"""Profile one single-sequence, single-model simulator process, without modifying the app."""
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median
import sys

# Collect worker 0's elapsed (including wait) and final node barrier times.
# Skip the first six verification graphs. Ignore draft graphs and prompt batches.
START = """
    bool measure = false;
    if (state->ith == 0 && cgraph->n_nodes > 2000 && cgraph->n_nodes < 14000 && total_graph < 38) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const struct ggml_tensor *z = cgraph->nodes[i];
            if (z->op == GGML_OP_MUL_MAT_ID && strncmp(z->name, "ffn_moe_gate-", 13) == 0) {
                measure = z->ne[2] == 2;
                if (measure) ++total_graph;
                break;
            }
        }
    }
    task_events_info_data_t before;
    const bool sampled = measure && total_graph > 6 && event_snapshot(&before);
    uint64_t t0 = measure ? mach_absolute_time() : 0;
    const uint64_t graph_start = t0;
    uint64_t expert_ticks = 0;
"""
BARRIER = """        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }"""
END = r"""
        if (measure) {
            const uint64_t t2 = mach_absolute_time();
            if (total_graph > 6) {
                elapsed_time[node_n-n_fused] += t2 - t0;
                waits[node_n-n_fused] += t2 - tend;
                if (node->op == GGML_OP_MUL_MAT_ID) expert_ticks += t2 - t0;
            }
            t0 = t2;
        }
    }
    if (sampled) {
        task_events_info_data_t after;
        if (event_snapshot(&after)) {
            const int k = total_graph - 7;
            graph_ticks[k] = t0 - graph_start;
            moe_ticks[k] = expert_ticks;
            faults[k] = after.faults - before.faults;
            pageins[k] = after.pageins - before.pageins;
        }
    }
    if (measure && total_graph == 38) {
        mach_timebase_info_data_t info;
        mach_timebase_info(&info);
        for (int k=0; k<32; ++k) {
            const double ms = info.numer / (info.denom * 1e6);
            if (graph_ticks[k]) fprintf(stderr, "GRAPH_TIME|%d|%.6f|%.6f|%d|%d\n", k,
                    graph_ticks[k]*ms, moe_ticks[k]*ms, faults[k], pageins[k]);
        }
#if defined(QWEN_SIM_VERIFY)
        fprintf(stderr, "VERIFY_PATH|%d|%d|%u\n", f32_calls, bf16_calls,
                atomic_load_explicit(&tp->qwen_arrivals, memory_order_relaxed));
#if defined(QWEN_TEST_BF_EXPAND)
        fprintf(stderr, "CORE_PATH|%d|%d\n", widened_nodes, private_states);
#endif
#endif
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const struct ggml_tensor *z = cgraph->nodes[i];
            if (!elapsed_time[i]) continue;
            const struct ggml_tensor *a = z->src[0];
            double us = info.numer / (info.denom * 1e3 * 32.0);
            fprintf(stderr,"OP_TIME|%d|%s|%s|%s|%s|%lld|%lld|%.5f|%.5f\n", i, ggml_op_name(z->op),
                    z->name, a ? a->name : "", a ? ggml_type_name(a->type) : "",
                    (long long)z->ne[0], (long long)z->ne[1], elapsed_time[i]*us, waits[i]*us);
        }"""


def instrument_routes(path):
    src = path.read_text()
    head = "static thread_ret_t ggml_graph_compute_thread(void * data) {"
    dispatch = "        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);"
    if any(src.count(marker) != 1 for marker in (head, dispatch)):
        raise ValueError("需要使用配套的 llama.cpp b13721 源码")
    src = src.replace(head, '#include "ExpertRoutes.h"\n' + head)
    print(src.replace(dispatch, """        if (state->ith == 0 && node->op == GGML_OP_MUL_MAT_ID &&
                qwen_depth_enabled(params.threadpool)) record_routes(cgraph, node_n);
""" + dispatch))


def instrument(path, rows=2):
    src = path.read_text()
    head = "static thread_ret_t ggml_graph_compute_thread(void * data) {"
    start = "    for (int node_n = 0; node_n < cgraph->n_nodes &&"
    barrier = BARRIER
    begin, end = START, END
    marker = "        mach_timebase_info_data_t info;"
    if "qwen_team_sync(&params);" in src:
        barrier = barrier.replace("ggml_barrier(state->threadpool)", "qwen_team_sync(&params)")
        begin = begin.replace("    const uint64_t graph_start", """    unsigned phase0 = measure ? atomic_load_explicit(&tp->phase[0].value, memory_order_relaxed) : 0;
    const uint64_t graph_start""")
        end = end.replace("            graph_ticks[k] =", """            phase_ticks[k] = atomic_load_explicit(&tp->phase[0].value, memory_order_relaxed) - phase0;
            graph_ticks[k] =""")
        end = end.replace(marker, r'''        for (int k=0; k<32; ++k) {
            fprintf(stderr, "TEAM_PATH|%d|%u\n", k, phase_ticks[k]);
        }
''' + marker)
        src = "static unsigned phase_ticks[32];\n" + src
    if "qwen_v16_chain(" in src:
        end = end.replace(marker, r'''        for (int k=0; k<cgraph->n_nodes; ++k) if (group_visits[k]) {
            fprintf(stderr, "TEAM_GROUP|%d|%d|%d\n", k, group_end[k], group_visits[k]);
        }
''' + marker)
        src = "static int group_visits[14000], group_end[14000];\n" + src
        dispatch = "        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);"
        src = src.replace(dispatch, dispatch + """
        if (measure && total_graph > 6 && n_fused > 0 &&
                (node->op == GGML_OP_SSM_CONV || node->ne[0] <= 32)) {
            if (group_visits[node_n] && group_end[node_n] != node_n + n_fused) abort();
            group_end[node_n] = node_n + n_fused;
            ++group_visits[node_n];
        }""")
    if any(src.count(marker) != 1 for marker in (head, start, barrier)):
        raise ValueError("需要使用配套的 llama.cpp b13721 源码")
    if rows == 4 and "#define QWEN_DELTA_NO_SCRATCH 1" in src:
        # Probe on worker 0 only, after the projection has validated every
        # worker's activation slice. Individual weights may still fall back.
        src = """#define QWEN_TEST_BF_EXPAND 1
static int last_wide, widened_nodes, private_states;
void qwen_test_bf_expand(int rows, int available);
void qwen_test_bf_expand(int rows, int available) {
    last_wide = rows == 4 && available;
}
""" + src
        fused = "        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);"
        if src.count(fused) != 1:
            raise ValueError("无法识别循环层融合节点")
        src = src.replace(fused, fused + """
        if (measure && total_graph > 6 && n_fused == 3 && node->op == GGML_OP_GATED_DELTA_NET &&
                node->src[2]->ne[2] == 4 && node->src[6] && node->op_params[2]) ++private_states;""")
    src = src.replace(head, """#include <mach/mach.h>
#include <mach/mach_time.h>
static uint64_t graph_ticks[32], moe_ticks[32];
static int faults[32], pageins[32];
static bool event_snapshot(task_events_info_data_t *events) {
    mach_msg_type_number_t n = TASK_EVENTS_INFO_COUNT;
    return task_info(mach_task_self(), TASK_EVENTS_INFO, (task_info_t)events, &n) == KERN_SUCCESS;
}
static uint64_t elapsed_time[14000], waits[14000];
static int total_graph;
#if defined(QWEN_SIM_VERIFY)
static int f32_calls, bf16_calls;
#endif
""" + head)
    src = src.replace(start, begin.replace("z->ne[2] == 2", f"z->ne[2] == {rows}") + start)
    dispatch = "} else if (!cplan->use_ref && qwen_small_forward(node, &params)) {"
    src = src.replace(dispatch, dispatch + """
#if defined(QWEN_SIM_VERIFY)
            if (measure && total_graph > 6 && node->op == GGML_OP_MUL_MAT) {
                if (node->src[0]->type == GGML_TYPE_F32) ++f32_calls;
                if (node->src[0]->type == GGML_TYPE_BF16) ++bf16_calls;
#if defined(QWEN_TEST_BF_EXPAND)
                if (node->src[0]->type == GGML_TYPE_BF16) widened_nodes += last_wide;
#endif
            }
#endif""")
    print(src.replace(barrier, "        const uint64_t tend = measure ? mach_absolute_time() : 0;\n" + barrier + end))


def report(path, rows=2, selection=False):
    times = defaultdict(lambda: [0, 0., 0.])
    indexes = set()
    graphs = []
    phases = []
    queries = keys = writes = weighted = joined = 0
    projections = 32 * (13 if selection else 22)
    core = verified = 0
    for s in path.read_text().splitlines():
        if s.startswith("TEAM_PATH|"):
            _, k, n = s.split("|")
            if int(k) != len(phases) or int(n) <= 0:
                raise ValueError("八线程阶段计数无效")
            phases.append(int(n))
        if s.startswith("CORE_PATH|"):
            expanded, dropped = map(int, s.split("|")[1:])
            if not 0 <= expanded <= projections or not 0 <= dropped <= 32*30:
                raise ValueError("投影或循环层计数超出范围")
            core += 1
            print(f"四行验证复用 BF16 扩展输入 {expanded}/{projections} 次，跳过私有临时状态写入 {dropped}/960 次。")
        if s.startswith("GRAPH_TIME|"):
            _, k, ms, moe, faults, pageins = s.split("|")
            if (int(k) != len(graphs) or not 0 <= float(moe) <= float(ms)
                    or not isfinite(float(ms)) or min(int(faults), int(pageins)) < 0):
                raise ValueError("单图测量记录无效")
            graphs.append((float(ms), float(moe), int(faults), int(pageins)))
        if s.startswith("VERIFY_PATH|"):
            f32, bf16, arrivals = map(int, s.split("|")[1:])
            if min(f32, bf16, arrivals) <= 0 or (selection and (f32, bf16) != (1280, projections)):
                raise ValueError("未命中预期的快速路径")
            verified += 1
            print(f"32 张图共使用 FP32 {rows} 行 {f32} 次，BF16 {rows} 行 {bf16} 次，八线程屏障计数 {arrivals}。")
        if not s.startswith("OP_TIME|"):
            continue
        _, i, op, name, source, dtype, width, batch, elapsed, wait = s.split("|")
        if name == "model.input_embed" and int(batch) != rows:
            raise ValueError("验证图行数不符")
        if int(i) in indexes or not 0 <= float(wait) <= float(elapsed) < 1e6:
            raise ValueError("测量记录重复或计时无效")
        indexes.add(int(i))
        if selection:
            queries += op == 'MUL_MAT' and '.indexer.q_proj.weight' in source
            keys += op == 'MUL_MAT' and '.indexer.k_proj.weight' in source
            writes += op == 'SET_ROWS' and name.startswith('cache_idx_k_l')
            weighted += op == 'CUSTOM' and name.startswith('ffn_moe_out-')
            joined += op == 'CUSTOM' and name.startswith('ffn_out-')
        key = {"MUL_MAT": "稠密矩阵乘", "MUL_MAT_ID": "专家", "GATED_DELTA_NET": "循环层"}.get(op, "其余")
        for group in ("全部", key):
            v = times[group]
            v[0] += 1
            v[1] += float(elapsed)/1000
            v[2] += float(wait)/1000
    if selection and (queries, keys, writes, weighted, joined) != (1, 10, 20, 40, 40):
        raise ValueError("索引共享、缓存写入或专家合并节点缺失")
    if selection and (len(graphs) != 32 or len(phases) != 32 or core != 1 or verified != 1
                      or not isclose(mean(g[0] for g in graphs), times["全部"][1], abs_tol=0.000015)):
        raise ValueError("索引共享图的计数或计时不完整")
    if times["专家"][0] != 80 or times["循环层"][0] != 30 or times["稠密矩阵乘"][0] != (506 if selection else 515):
        raise ValueError("未得到预期的 Qwen4 验证图")
    if phases:
        if len(phases) != 32 or min(phases) < len(indexes) - 1:
            raise ValueError("八线程阶段计数未覆盖所有测量节点")
        print(f"各图使用独立线程计数同步 {min(phases)} 至 {max(phases)} 次。")
    if graphs or selection:
        if len(graphs) != 32:
            raise ValueError("缺少部分计算图的事件计数")
        duration, moe, faults, pageins = zip(*graphs)
        print(f"单图中位数 {median(duration):.3f} ms，专家部分中位数 {median(moe):.3f} ms，"
              f"进程合计缺页 {sum(faults)} 次，实际调入 {sum(pageins)} 次。")
    for k in ("稠密矩阵乘", "专家", "循环层", "其余", "全部"):
        n, elapsed, wait = times[k]
        print(f"{k}  {n} 个节点  {elapsed:.3f} ms  含线程 0 末尾等待 {wait:.3f} ms")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1:3] == ["--routes", "--instrument"]:
        instrument_routes(Path(sys.argv[3]))
        sys.exit(0)
    rows = 2
    selection = sys.argv[1:2] == ["--selection"]
    if selection or sys.argv[1:2] == ["--four"]:
        rows = 4
        del sys.argv[1]
    if len(sys.argv) == 3 and sys.argv[1] == "--instrument":
        instrument(Path(sys.argv[2]), rows)
    elif len(sys.argv) == 2:
        report(Path(sys.argv[1]), rows, selection)
    else:
        sys.exit("用法  python3 -B Tests/TraceVerification.py [--four|--selection] [--instrument] <文件>")
