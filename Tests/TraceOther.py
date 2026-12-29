"""Add DYNAMIC_GRAPH and per-shape DYNAMIC_OP to the v23 Linear CPU source.

Run from the project root. Capture both prefixes in their original order.
The CPU loop samples only the coordinator's clock. Grouping happens after
the final join and qp_end, with no activations or token IDs in the output.
"""
from pathlib import Path
import runpy
import sys

# Keep the same twelve labels as the previous paging measurements.
CLASSIFIER = runpy.run_path("Tests/TracePaging.py")["HEAD"]
HEAD = CLASSIFIER + r"""
struct v24_sample {
    uint64_t ticks, wait;
    int index, fused;
};
// The coordinator is also worker zero. The non-OpenMP CPU backend calls
// both functions on this same thread, synchronously for each graph.
enum { V24_LIMIT = 4096, V24_SLOTS = 512 };
static _Thread_local struct {
    struct v24_sample rec[V24_LIMIT];
    int count;
} v24_capture;

struct v24_key {
    int64_t ne[4];
    int type, fused;
    char chain[160], role[GGML_MAX_NAME], source[GGML_MAX_NAME];
};
struct v24_bucket {
    struct v24_key key;
    uint64_t ticks, wait;
    unsigned count;
};

// Collapse auto-assigned node numbers, layer indices and view suffixes.
// Preserve useful names such as conv_input, cache_spk_l, q_conv_predelta.
static void v24_role(char *dst, const char *name) {
    if (!name || !strncmp(name,"node_",5)) name = "-";
    int len=0;
    for (const char *p=name; *p && *p!=' ' && *p!='(' && len<GGML_MAX_NAME-1; ++p) {
        if (*p>='0' && *p<='9' && p>name && (p[-1]=='-' || p[-1]=='.' || p[-1]=='l')) {
            if (p[-1]=='-') --len;
            while (p[1]>='0' && p[1]<='9') ++p;
            if (*++p == 0 || *p==' ' || *p=='(') break;
            if (*p=='.') continue;
        }
        dst[len++] = *p == '|' ? '_' : *p;
    }
    if (!len) dst[len++] = '-';
    dst[len] = 0;
}

static bool v24_add(struct v24_bucket *table, const struct ggml_cgraph *g,
                    const struct v24_sample *s) {
    const struct ggml_tensor *t = g->nodes[s->index];
    struct v24_key key;
    memset(&key, 0, sizeof key);
    memcpy(key.ne, t->ne, sizeof key.ne);
    key.type = (int)t->type;
    key.fused = s->fused;
    v24_role(key.role, t->name);
    v24_role(key.source, t->src[0] ? t->src[0]->name : NULL);
    size_t len = 0;
    for (int i=0; i<=s->fused; ++i) {
        const char *op = ggml_op_desc(g->nodes[s->index+i]);
        const size_t n = strlen(op);
        if (len + (i!=0) + n >= sizeof key.chain) return false;
        if (i) key.chain[len++]='+';
        memcpy(key.chain+len,op,n);
        len+=n;
    }
    unsigned hash = (unsigned)t->op * 137u + key.fused;
    for (int i=0; i<4; ++i) hash = hash * 31u + (unsigned)key.ne[i];
    for (const char *c=key.role; *c; ++c) hash = hash * 31u + (unsigned)*c;
    for (int i=0; i<V24_SLOTS; ++i) {
        struct v24_bucket *b = table + ((hash+i) & (V24_SLOTS-1));
        if (!b->count) b->key = key;
        else if (memcmp(&key, &b->key, sizeof key)) continue;
        ++b->count;
        b->ticks += s->ticks;
        b->wait += s->wait;
        return true;
    }
    return false;
}

// Formatting and hashing are outside the measured graph and its paging window.
static void v24_output(const struct ggml_cgraph *g, int width) {
    unsigned counts[12] = {0};
    uint64_t times[12] = {0};
    struct v24_bucket *table = calloc(V24_SLOTS, sizeof(*table));
    bool ok = table && v24_capture.count > 0 && v24_capture.count <= V24_LIMIT;
    for (int i=0; ok && i<v24_capture.count; ++i) {
        const struct v24_sample *s = &v24_capture.rec[i];
        const int group = profile_group(g->nodes[s->index]);
        ++counts[group];
        times[group] += s->ticks;
        if (group == 10) ok = v24_add(table,g,s);
    }
    if (!ok) {
        fprintf(stderr, "DYNAMIC_GRAPH|capture-overflow\n");
        free(table);
        return;
    }
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    const double us = info.numer / (info.denom * 1e3);
    char line[1024];
    int pos = snprintf(line, sizeof line, "DYNAMIC_GRAPH|%d", width);
    for (int j=0; j<12; ++j)
        pos += snprintf(line+pos, sizeof line-pos, "|%u|%.4f", counts[j], times[j]*us);
    fprintf(stderr, "%s\n", line);
    for (int j=0; j<V24_SLOTS; ++j) {
        const struct v24_bucket *b=&table[j];
        if (!b->count) continue;
        const struct v24_key *k=&b->key;
        fprintf(stderr, "DYNAMIC_OP|%d|%s|%s|%s|%s|%lld|%lld|%lld|%lld|%d|%u|%.4f|%.4f\n",
                width,k->chain,k->role,k->source,ggml_type_name((enum ggml_type)k->type),
                (long long)k->ne[0],(long long)k->ne[1],(long long)k->ne[2],(long long)k->ne[3],
                k->fused,b->count,b->ticks*us,b->wait*us);
    }
    free(table);
}
"""
BEGIN = r"""
    struct v24_sample *const trace = state->ith == 0 && tp->pager && tp->pager->rows
        ? v24_capture.rec : NULL;
    int trace_count = 0;
    uint64_t mark = trace ? mach_absolute_time() : 0;
"""
END = r"""
        const uint64_t before_sync = trace ? mach_absolute_time() : 0;
        if (node_n + 1 < cgraph->n_nodes) {
            qwen_team_sync(&params);
        }
        if (trace) {
            const uint64_t now = mach_absolute_time();
            if (trace_count < V24_LIMIT)
                trace[trace_count] = (struct v24_sample){now-mark,now-before_sync,node_n-n_fused,n_fused};
            ++trace_count;
            mark=now;
        }
    }
"""
JOIN = r"""
    if (trace) {
        const uint64_t tail = mach_absolute_time()-mark;
        if (trace_count>0 && trace_count<=V24_LIMIT) {
            trace[trace_count-1].ticks += tail;
            trace[trace_count-1].wait += tail;
        }
        v24_capture.count = trace_count;
    }
"""
FLUSH = r"""
    if (threadpool->pager && threadpool->pager->rows && ret == GGML_STATUS_SUCCESS)
        v24_output(cgraph,threadpool->pager->rows);
"""


def instrument(src):
    entry = 'static thread_ret_t ggml_graph_compute_thread(void * data) {'
    loop = '    for (int node_n = 0; node_n < cgraph->n_nodes &&'
    barrier = ('        if (node_n + 1 < cgraph->n_nodes) {\n'
               '            qwen_team_sync(&params);\n        }\n    }')
    final = '    ggml_barrier(state->threadpool);'
    end = '    qp_end(threadpool->pager, ret);'
    for key in [entry, loop, barrier, final, end, 'qp_node(tp->pager',
                'const int n_fused = ggml_cpu_try_fuse_ops(', 'qwen_replay_conv(cgraph,node_n,params)']:
        if src.count(key) != 1:
            raise ValueError(f'Expected one Linear CPU anchor, found {src.count(key)} for {key!r}')
    if 'DYNAMIC_GRAPH|' in src:
        raise ValueError('Input already instrumented')
    return (src.replace(entry, HEAD + entry).replace(loop, BEGIN + loop)
            .replace(barrier, END).replace(final, final + JOIN).replace(end, end + FLUSH))


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    if source.resolve() == output.resolve():
        sys.exit("Choose a separate output path")
    output.write_text(instrument(source.read_text()))
