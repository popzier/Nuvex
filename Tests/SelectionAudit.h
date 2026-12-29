// Test binary only. Count real graph nodes at the start of each evaluation,
// without registering a callback (which would disable graph simplifications).
static void selection_audit(const struct ggml_cgraph *g) {
    int q=0,k=0,writes=0,pools=0,rows=0,light=0,selected=0,attn=0,weighted=0,joined=0;
    for (int i=0; i<g->n_nodes; ++i) {
        const struct ggml_tensor *z=g->nodes[i];
        if (!(z->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        if (z->op==GGML_OP_MUL_MAT) {
            if (strstr(z->src[0]->name, ".indexer.q_proj.weight")) ++q;
            if (strstr(z->src[0]->name, ".indexer.k_proj.weight")) ++k;
        }
        if (z->op==GGML_OP_SET_ROWS && strstr(z->name,"cache_idx_k_l")) ++writes;
        if (z->op==GGML_OP_LIGHTNING_INDEXER) {
            ++light;
            pools = (int)z->ne[0];
            rows = (int)z->ne[1];
        }
        if (z->op==GGML_OP_CUSTOM && !strncmp(z->name,"indexer_sel_rows-",17)) ++selected;
        if (z->op==GGML_OP_FLASH_ATTN_EXT) ++attn;
        if (z->op==GGML_OP_CUSTOM && !strncmp(z->name,"ffn_moe_out-",12) && z->src[1]) ++weighted;
        if (z->op==GGML_OP_CUSTOM && !strncmp(z->name,"ffn_out-",8) && z->src[2]) ++joined;
    }
    if (attn || k || q) fprintf(stderr,"SELECTION|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d\n",
                                rows,pools,q,k,writes,light,selected,attn,weighted,joined);
}
