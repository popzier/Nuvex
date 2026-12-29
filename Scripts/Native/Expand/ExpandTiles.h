#pragma once
// Included by the private copy of BatchExperts.h after qwen_routes.
// The complete node is separated from the next by ggml's graph barrier.
void qwen_expand_tile(enum ggml_type type, int nb, int nr, int count, float *const dst[],
                      void *buffer, const void *source, const void *const inputs[]);

static int qwen_expand_layer(const char *name, bool gate) {
    if (strncmp(name, "blk.", 4)) return -1;
    const char *s = name+4;
    if (*s < '0' || *s > '9') return -1;
    int id = *s++ - '0';
    if (*s >= '0' && *s <= '9') id = id*10 + *s++ - '0';
    if (id >= QWEN_BANKS || strcmp(s, gate ? ".ffn_gate_exps.weight" : ".ffn_down_exps.weight")) return -1;
    return id;
}

// Only worker zero may mutate the banks. A hit stays pinned until this
// node finishes. New entries are filled by the same disjoint tasks which
// consume them, so there is no extra copy pass or partially published hit.
static void qwen_expand_plan(struct qwen_expansion *c, const struct qwen_routes *routes,
                             const struct ggml_tensor *w, const struct ggml_tensor *up) {
    const bool gate = up != NULL;
    const int layer = qwen_expand_layer(w->name, gate);
    for (int i=0; i<routes->count; ++i) {
        const int e = routes->experts[i];
        if (e >= 0) c->jobs[e].entry = NULL;
    }
    if (layer < 0) return;
    const int from = c->capacity*layer/QWEN_BANKS;
    const int limit = c->capacity*(layer+1)/QWEN_BANKS - from;
    const int planes = gate ? 2 : 1;
    const int base = !gate && (c->planes & 1) ? 2*c->capacity : 0;
    const size_t stride = planes*QWEN_MATRIX_BYTES;
    char *arena = c->arena + (size_t)base*QWEN_MATRIX_BYTES + (size_t)from*stride;
    struct qwen_bank *bank = &c->layer[layer][!gate];
    const void *other = up ? up->data : NULL;
    if (bank->weight != w->data || bank->up != other || bank->type != w->type ||
        bank->clock == UINT32_MAX) {
        if (bank->weight) {
            c->totals.resets++;
            c->totals.occupied -= bank->used*stride;
        }
        memset(bank, 0, sizeof(*bank));
        memset(bank->slot, -1, sizeof(bank->slot));
        bank->weight = w->data;
        bank->up = other;
        bank->type = w->type;
    }
    c->totals.batches++;
    if (bank->clock && !(bank->clock % 32)) {
        for (int i=0; i<QWEN_EXPERTS; ++i) bank->freq[i] >>= 1;
    }
    const uint32_t now = ++bank->clock;
    int pending[64], n = 0;
    for (int i=0; i<routes->count; ++i) {
        const int e = routes->experts[i];
        if (e < 0) continue;
        ++c->totals.lookups;
        bank->last[e] = now;
        int f = bank->freq[e];
        for (int r = routes->head[e+1]; r >= 0; r = routes->next[r]) ++f;
        bank->freq[e] = (uint16_t)f;
        const int slot = bank->slot[e];
        if (slot >= 0) {
            c->jobs[e] = (struct qwen_fill){arena + slot*stride, false};
            c->totals.hits++;
        } else if (f >= c->threshold) {
            int j = n++;
            while (j && bank->freq[pending[j-1]] < f) {
                pending[j] = pending[j-1];
                --j;
            }
            pending[j] = e;
        }
    }
    // Limit cold conversion work per layer and projection group.
    for (int i=0; i<n && i<2; ++i) {
        const int e = pending[i];
        int slot = bank->used;
        if (bank->used < limit) {
            ++bank->used;
            c->totals.occupied += stride;
        } else {
            int victim = -1;
            for (int j=0; j<limit; ++j) {
                const int k = bank->key[j];
                if (bank->last[k] == now) continue;
                if (victim < 0 || bank->freq[k] < bank->freq[victim] ||
                   (bank->freq[k] == bank->freq[victim] && bank->last[k] < bank->last[victim])) victim = k;
            }
            if (victim < 0 || bank->freq[e] < bank->freq[victim]+4) break;
            slot = bank->slot[victim];
            bank->slot[victim] = -1;
            c->totals.evictions++;
        }
        bank->slot[e] = (int16_t)slot;
        bank->key[slot] = (int16_t)e;
        c->jobs[e] = (struct qwen_fill){arena + slot*stride, true};
        c->totals.packs++;
    }
}

static struct qwen_expansion *qwen_expand_prepare(const struct ggml_compute_params *p,
        const struct qwen_routes *routes, const struct ggml_tensor *w, const struct ggml_tensor *up) {
    struct qwen_expansion *c = p->threadpool->expansion;
    if (!c || !c->enabled || !(c->planes & (up ? 1 : 2))) return NULL;
#if defined(QWEN_FOLD)
    if (!up || w->type != GGML_TYPE_IQ1_S) return NULL;
#endif
    if (p->ith == 0) qwen_expand_plan(c, routes, w, up);
    return c;
}

static inline void qwen_expand_compute(const struct qwen_fill *job, int first, int expert,
        const struct qwen_routes *routes, const struct ggml_tensor *w, const struct ggml_tensor *up,
        float *result, const char *activations, size_t stride) {
    const int height = up ? 64 : 256;
    const int width = up ? 512 : 2048;
    const int blocks = up ? 8 : 2;
    char *tile = job->entry + first/height * QWEN_TILE_BYTES;
    const void *weight = job->pack ? (const char *)w->data + expert*w->nb[2] + first*w->nb[1] : NULL;
    const void *upper = up && job->pack ? (const char *)up->data + expert*up->nb[2] + first*up->nb[1] : NULL;
    int row = routes->head[expert+1];
    while (row >= 0) {
        int slots[4], count = 0;
        float g[4][64], u[4][64], *dst[4], *other[4];
        const void *inputs[4];
        while (row >= 0 && count < 4) {
            slots[count] = row;
            dst[count] = up ? g[count] : result + row*width + first;
            other[count] = u[count];
            inputs[count] = activations + (up ? row/8 : row)*stride;
            row = routes->next[row];
            ++count;
        }
        qwen_expand_tile(w->type, blocks, height, count, dst, tile, weight, inputs);
        if (up) {
            qwen_expand_tile(w->type, blocks, height, count, other, tile + QWEN_MATRIX_BYTES, upper, inputs);
            for (int j=0; j<count; ++j)
                ggml_vec_swiglu_f32(height, result + slots[j]*width + first, g[j], u[j]);
        }
        weight = NULL;
        upper = NULL;
    }
}
