// Exhaustive simulator check. The reference expf is deliberately scalar.
#include "Exp.h"
#include <stdio.h>
#include <string.h>

static uint64_t checked;
static int check(uint32_t bits) {
    float src[16], dst[16];
    for (unsigned j = 0; j < 16; ++j) {
        const uint32_t v = bits + j;
        memcpy(src+j, &v, sizeof v);
    }
    qg_exp16(src, dst);
    for (unsigned j = 0; j < 16; ++j) {
        float r = expf(-src[j]);
        if (memcmp(dst+j, &r, sizeof r)) {
            fprintf(stderr, "exp(%a) returned %a vs %a\n", -(double)src[j], (double)dst[j], (double)r);
            return 1;
        }
    }
    checked += 16;
    return 0;
}

int main(void) {
    for (uint32_t sign = 0; sign < 2; ++sign)
        for (uint32_t i = 0; i < 0x42000000; i += 16)
            if (check(i | sign<<31)) return 1;
    printf("GateExp matched %llu finite inputs with |x| < 32, including both zeros.\n", (unsigned long long)checked);
    // Check edges, over/underflow, infinities and NaNs on the scalar path.
    checked = 0;
    for (uint32_t sign = 0; sign < 2; ++sign) {
        for (uint32_t i = 0x42000000; i < 0x7f800000; i += 32768)
            if (check(i | sign<<31)) return 1;
        if (check(0x7f7ffff8 | sign<<31) || check(0x7fc00100 | sign<<31)) return 1;
    }
    printf("GateExp matched %llu fallback inputs.\n", (unsigned long long)checked);
    return 0;
}
