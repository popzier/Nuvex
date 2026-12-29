// Standalone trace only. Called by worker 0 before the fused gate/up node.
// Only the main model has a graph this large. The per-pool flag starts after
// prompt processing. The verifier checks every layer and batch afterwards.
static void record_routes(const struct ggml_cgraph *graph, int n) {
    const struct ggml_tensor *gate = graph->nodes[n];
    if (graph->n_nodes < 2000 || strncmp(gate->name, "ffn_moe_gate-", 13)) return;
    GGML_ASSERT(n + 3 < graph->n_nodes);
    const struct ggml_tensor *up = graph->nodes[n+1], *down = graph->nodes[n+3];
    const struct ggml_tensor *ids = gate->src[2];
    GGML_ASSERT(up->op == GGML_OP_MUL_MAT_ID && down->op == GGML_OP_MUL_MAT_ID);
    GGML_ASSERT(ids && ids == up->src[2] && ids == down->src[2] && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(ids->ne[0] == 8 && ids->ne[1] >= 1 && ids->ne[1] <= 4);
    const struct ggml_tensor *matrices[] = {gate->src[0], up->src[0], down->src[0]};
    size_t bytes = 0;
    for (int m = 0; m < 3; ++m) {
        GGML_ASSERT(matrices[m]->ne[2] == 256 && ggml_is_contiguous(matrices[m]));
        bytes += matrices[m]->nb[2];
    }
    // Emit a single log line per layer to avoid interleaving stdio calls.
    static const char hex[] = "0123456789abcdef";
    char routed[65];
    int k = 0;
    for (int t = 0; t < ids->ne[1]; ++t) {
        for (int i = 0; i < 8; ++i) {
            int32_t expert;
            memcpy(&expert, (const char *)ids->data + t*ids->nb[1] + i*ids->nb[0], sizeof expert);
            GGML_ASSERT(expert >= 0 && expert < 256);
            routed[k++] = hex[expert >> 4];
            routed[k++] = hex[expert & 15];
        }
    }
    routed[k] = 0;
    fprintf(stderr, "EXPERT|%s|%zu|%s\n", gate->name + 13, bytes, routed);
}
