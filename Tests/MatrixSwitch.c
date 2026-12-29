// Test-only control for ReplayExperts. Compile against the previous (Fold)
// headers. The candidate's functions live in the real simulator packed.o.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include <stdatomic.h>
#define qwen_iq1_s_rows prior_iq1_s_rows
#define qwen_iq1_s_shared prior_iq1_s_shared
#define qwen_iq1_m_rows prior_iq1_m_rows
#define qwen_iq1_m_shared prior_iq1_m_shared
#define qwen_iq1_m_multi prior_iq1_m_multi
#define qwen_iq1_s_multi prior_iq1_s_multi
#define qwen_iq2_rows prior_iq2_rows
#define qwen_iq2_xs_rows prior_iq2_xs_rows
#define qwen_iq2_xs_shared prior_iq2_xs_shared
#define qwen_iq2_xxs_shared prior_iq2_xxs_shared
#define qwen_iq2_xxs_multi prior_iq2_xxs_multi
#define qwen_iq2_xs_multi prior_iq2_xs_multi
#include "IQ1Multi.h"
#include "IQ2Multi.h"
#include "IQ2XSMulti.h"
#undef qwen_iq1_m_rows
#undef qwen_iq1_s_rows
#undef qwen_iq1_s_shared
#undef qwen_iq2_rows
#undef qwen_iq2_xs_rows
#undef qwen_iq2_xs_shared
#undef qwen_iq2_xs_multi
#undef qwen_iq1_m_shared
#undef qwen_iq1_m_multi
#undef qwen_iq1_s_multi
#undef qwen_iq2_xxs_shared
#undef qwen_iq2_xxs_multi

// -1 is the untimed candidate pass. The coordinator only changes the mode
// after the graph has completed. Do not update the counter while timing.
static atomic_uint visited;
static atomic_int mode;
void qwen_set_schedule(int id) { atomic_store(&mode, id); }
unsigned qwen_multis_used(void) { return atomic_load(&visited); }
static inline int current(unsigned bit) {
    int m = atomic_load_explicit(&mode, memory_order_relaxed);
    if (m == -1) atomic_fetch_or_explicit(&visited, bit, memory_order_relaxed);
    return m != 0;
}
#define BRIDGE(name, bit, params, args)                      \
    extern __typeof__(prior_##name) qwen_##name;              \
    void test_##name params {                                 \
        if (current(bit)) qwen_##name args;                   \
        else prior_##name args;                               \
    }

#define SHARED int nr, float *a, float *b, const void *x, const void *y0, const void *y1
#define MULTI int nr, int n, float *const dst[], const void *x, const void *const y[]
// Route unchanged kernels through the same TU, too. Otherwise the
// control alternates between two private copies of the lookup tables.
#define ROWS int nr, float *dst, const void *x, const void *y
BRIDGE(iq1_s_rows, 0u, (ROWS), (nr, dst, x, y))
BRIDGE(iq1_m_rows, 0u, (ROWS), (nr, dst, x, y))
BRIDGE(iq1_s_shared, 0u, (SHARED), (nr, a, b, x, y0, y1))
BRIDGE(iq2_rows, 0u, (int nb, ROWS), (nb, nr, dst, x, y))
BRIDGE(iq2_xs_rows, 0u, (int nb, ROWS), (nb, nr, dst, x, y))
BRIDGE(iq2_xs_shared, 0u, (int nb, SHARED), (nb, nr, a, b, x, y0, y1))
BRIDGE(iq2_xs_multi, 0u, (int nb, MULTI), (nb, nr, n, dst, x, y))
BRIDGE(iq1_m_shared, 1u, (SHARED), (nr, a, b, x, y0, y1))
BRIDGE(iq2_xxs_shared, nb == 8 ? 2u : 4u, (int nb, SHARED), (nb, nr, a, b, x, y0, y1))
// Count each expert type separately at depths three and four.
BRIDGE(iq1_s_multi, 8u << (n - 3), (MULTI), (nr, n, dst, x, y))
BRIDGE(iq1_m_multi, 32u << (n - 3), (MULTI), (nr, n, dst, x, y))
BRIDGE(iq2_xxs_multi, (nb == 8 ? 128u : 512u) << (n - 3),
       (int nb, MULTI), (nb, nr, n, dst, x, y))
