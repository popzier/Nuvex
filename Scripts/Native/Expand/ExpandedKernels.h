#pragma once
// Included in the isolated arm/quants.c compilation only.
#if defined(QWEN_FOLD)
#include "Ternary.h"
#include "IQ2XSMulti.h"
#else
#include "ExpertIQ1.h"
#include "ExpertIQ2.h"
#endif

void qwen_expand_tile(enum ggml_type type, int nb, int nr, int count, float *const dst[],
                      void *buffer, const void *source, const void *const inputs[]);

void qwen_expand_tile(enum ggml_type type, int nb, int nr, int count, float *const dst[],
                      void *buffer, const void *source, const void *const inputs[]) {
#if defined(QWEN_FOLD)
    GGML_ASSERT(type == GGML_TYPE_IQ1_S && nb == 8 && nr == 64 && count >= 1 && count <= 4);
    if (source) qwen_fold_pack(nr, buffer, source);
    qwen_fold_run(nr, count, dst, buffer, inputs);
#else
    switch (type) {
        case GGML_TYPE_IQ1_S:
            if (source) qwen_pack_iq1_s(nr, buffer, source);
            qwen_run_iq1_s(nr, count, dst, buffer, inputs);
            break;
        case GGML_TYPE_IQ1_M:
            if (source) qwen_pack_iq1_m(nr, buffer, source);
            qwen_run_iq1_m(nr, count, dst, buffer, inputs);
            break;
        case GGML_TYPE_IQ2_XXS:
            if (source) qwen_pack_iq2_xxs(nb, nr, buffer, source);
            qwen_run_iq2_xxs(nb, nr, count, dst, buffer, inputs);
            break;
        case GGML_TYPE_IQ2_XS:
            if (source) qwen_pack_iq2_xs(nb, nr, buffer, source);
            qwen_run_iq2_xs(nb, nr, count, dst, buffer, inputs);
            break;
        default: GGML_ABORT("unexpected expanded expert format");
    }
#endif
}
