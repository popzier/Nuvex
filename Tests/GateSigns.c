// MatrixSwitch.c narrowed to the only modified entry. Both versions use
// the same original IQ2 magnitude and sign tables, and every other kernel
// has one implementation. Modes change only between synchronous graphs.
#include <stdatomic.h>

#define PARAMS int nb, int nr, float *dst, const void *x, const void *y
extern void prior_iq2_rows(PARAMS);
extern void qwen_iq2_rows(PARAMS);
void test_iq2_rows(PARAMS);
void qwen_set_schedule(int id);
unsigned qwen_multis_used(void);
static atomic_int mode;
static atomic_uint calls[2][3];

void qwen_set_schedule(int id) { atomic_store(&mode, id); }
void test_iq2_rows(PARAMS) {
    const int m = atomic_load_explicit(&mode, memory_order_relaxed);
    const int candidate = m == -1 || m == 1;
    // Count only in the two warm-up passes. One tile has 512 GGUF blocks.
    if (m < 0) {
        const unsigned k = nb == 8 && nr == 64 ? 0 : nb == 2 && nr == 256 ? 1 : 2;
        atomic_fetch_add_explicit(&calls[candidate][k], 1u, memory_order_relaxed);
    }
    if (candidate) qwen_iq2_rows(nb, nr, dst, x, y);
    else prior_iq2_rows(nb, nr, dst, x, y);
}
#undef PARAMS

#include <stdio.h>
unsigned qwen_multis_used(void) {
    unsigned mask = 0;
    for (int k = 0; k < 3; ++k) {
        const unsigned old = atomic_load(&calls[0][k]), new_count = atomic_load(&calls[1][k]);
        printf("TILES|%s|%u|%u\n", k == 0 ? "gate-up" : k == 1 ? "down" : "unexpected", old, new_count);
        if (old != new_count || (k == 2 && old)) return 0;
        if (old) mask |= 1u << k;
    }
    return mask;
}
