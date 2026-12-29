"""Instrument every main verification graph on the dynamic MTP path."""
from pathlib import Path
import sys

# Assign one group to each dispatch including any fused nodes and the
# worker barrier. No snapshots of tokens, queries or hidden activations.
HEAD = r"""
static int profile_group(const struct ggml_tensor *node) {
    if (node->op == GGML_OP_MUL_MAT_ID) return 0;
    if (node->op == GGML_OP_GATED_DELTA_NET) return 1;
    if (node->op != GGML_OP_MUL_MAT) return 10;
    const char *name = node->src[0]->name;
    if (strcmp(name, "output.weight") == 0) return 2;
    if (strstr(name, "hc_")) return 3;
    if (strstr(name, ".attn_qkv_gate.") || strstr(name, ".ssm_")) return 4;
    if (strstr(name, ".attn_")) return 5;
    if (strstr(name, ".ffn_gate_inp.weight")) return 6;
    if (strstr(name, "_shexp.")) return 7;
    if (strstr(name, "indexer.")) return 8;
    if (strstr(name, "ple_")) return 9;
    return 11;
}
"""
BEGIN = r"""
    const int width = state->ith == 0 && tp->pager ? tp->pager->rows : 0;
    unsigned counts[12] = {0};
    uint64_t times[12] = {0};
    uint64_t mark = width ? mach_absolute_time() : 0;
    int last_group = -1;
"""
END = r"""
        if (width) {
            uint64_t now = mach_absolute_time();
            int group = profile_group(node);
            last_group = group;
            ++counts[group];
            times[group] += now - mark;
            mark = now;
        }
    }
"""
FLUSH = r"""
    if (last_group >= 0) {
        // The last op skips qwen_team_sync. Account for its wait at the
        // existing final worker barrier before formatting the trace.
        times[last_group] += mach_absolute_time() - mark;
        mach_timebase_info_data_t info;
        mach_timebase_info(&info);
        const double us = info.numer / (info.denom * 1e3);
        char line[1024];
        int pos = snprintf(line, sizeof line, "DYNAMIC_GRAPH|%d", width);
        for (int j=0; j < 12; ++j) {
            pos += snprintf(line+pos, sizeof line-pos, "|%u|%.4f", counts[j], times[j]*us);
        }
        fprintf(stderr, "%s\n", line);
    }
"""


def instrument(s):
    entry = 'static thread_ret_t ggml_graph_compute_thread(void * data) {'
    loop = '    for (int node_n = 0; node_n < cgraph->n_nodes &&'
    barrier = '            qwen_team_sync(&params);\n        }\n    }'
    final = '    ggml_barrier(state->threadpool);'
    if 'qp_node(tp->pager' not in s or any(s.count(k) != 1 for k in [entry, loop, barrier, final]):
        raise ValueError('未找到预期的验证图执行入口')
    body = barrier.rsplit('\n', 1)[0]
    return (s.replace(entry, HEAD + entry).replace(loop, BEGIN + loop)
            .replace(barrier, body + END).replace(final, final + FLUSH))


if __name__ == '__main__':
    print(instrument(Path(sys.argv[1]).read_text()))
