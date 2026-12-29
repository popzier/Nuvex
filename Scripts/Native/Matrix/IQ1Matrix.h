#pragma once
// Include after IQ1S.h on little-endian ARM64 with I8MM. The caller
// initializes the shared 32 KiB signed grid before dispatch. Each vector
// has 8 blocks of 256 elements. The slot count is specialized to 2, 3 or 4.
static inline __attribute__((always_inline)) uint64x2x4_t qwen_iq1_m_indices(const block_iq1_m *w) {
    const uint8x16_t high = vld1q_u8(w->qh);
    const uint8x16x2_t h = vzipq_u8(vandq_u8(high, vdupq_n_u8(15)), vshrq_n_u8(high, 4));
    const uint8x16x2_t a = vzipq_u8(vld1q_u8(w->qs), h.val[0]);
    const uint8x16x2_t b = vzipq_u8(vld1q_u8(w->qs + 16), h.val[1]);
    return (uint64x2x4_t){{vreinterpretq_u64_u8(a.val[0]), vreinterpretq_u64_u8(a.val[1]),
                           vreinterpretq_u64_u8(b.val[0]), vreinterpretq_u64_u8(b.val[1])}};
}
static inline __attribute__((always_inline)) void qwen_iq1_m_matrix(int nr, int count, float *const dst[],
                                                                    const block_iq1_m *x, const void *const vy[]) {
    if (nr <= 0)
        return;
    // Each pair of inputs supplies the two rows of an I8MM tile.
    // For a third input, duplicate its bytes but never write a fourth output.
    int8x16_t act[8][32][2];
    float32x4_t yd[8][2];
    const int pairs = (count + 1) / 2;
    for (int i = 0; i < 8; ++i)
        for (int p = 0; p < pairs; ++p) {
            const block_q8_K *a = (const block_q8_K *)vy[p * 2] + i,
                             *b = (const block_q8_K *)vy[p * 2 + 1 < count ? p * 2 + 1 : p * 2] + i;
            yd[i][p] = (float32x4_t){a->d, a->d, b->d, b->d};
            for (int j = 0; j < 16; ++j) {
                int64x2_t l = vreinterpretq_s64_s8(vld1q_s8(a->qs + j * 16)),
                          h = vreinterpretq_s64_s8(vld1q_s8(b->qs + j * 16));
                act[i][2 * j + 0][p] = vreinterpretq_s8_s64(vzip1q_s64(l, h));
                act[i][2 * j + 1][p] = vreinterpretq_s8_s64(vzip2q_s64(l, h));
            }
        }
    int r = 0;
    for (; r + 1 < nr; r += 2) {
        float32x4_t acc[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
#pragma clang loop unroll(disable)
        for (int i = 0; i < 8; ++i) {
            const block_iq1_m *w = x + r * 8 + i;
            uint64x2x4_t ia = qwen_iq1_m_indices(w), ib = qwen_iq1_m_indices(w + 8);
            // The high nibbles of four 16-bit words form the FP16 multiplier.
            // Interleave the remaining odd integer scales in output-row order.
            uint64_t raw[2];
            memcpy(raw, w->scales, 8);
            memcpy(raw + 1, w[8].scales, 8);
            const uint16_t da = (uint16_t)(((raw[0] & 0xf000f000f000f000ULL) * 0x1001001001ULL) >> 48);
            const uint16_t db = (uint16_t)(((raw[1] & 0xf000f000f000f000ULL) * 0x1001001001ULL) >> 48);
            const uint8x16_t sc = vreinterpretq_u8_u64(vld1q_u64(raw));
            int16x8_t scale[4];
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const uint8x16_t idx = {0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9};
                const int16x8_t shifts = {1, 1, -2, -2, -5, -5, -8, -8};
                const uint16x8_t z = vreinterpretq_u16_u8(vqtbl1q_u8(sc, vaddq_u8(idx, vdupq_n_u8(2 * j))));
                scale[j] = vreinterpretq_s16_u16(
                    vorrq_u16(vandq_u16(vshlq_u16(z, shifts), vdupq_n_u16(14)), vdupq_n_u16(1)));
            }
            int32x4_t v[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; k++) {
                uint64_t a = ia.val[k / 2][k % 2], b = ib.val[k / 2][k % 2];
                __asm__("" : "+r"(a), "+r"(b));
                // Every two groups of eight weights share a multiplier.
                // A grid entry is exactly eight times the adjusted ternary weight.
                int32x4_t dot[2][2] = {{{0}, {0}}, {{0}, {0}}};
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const int8x16_t vec = vcombine_s8(qwen_iq1m_grid[(uint16_t)(a >> (16 * j))],
                                                      qwen_iq1m_grid[(uint16_t)(b >> (16 * j))]);
#pragma clang loop unroll(full)
                    for (int p = 0; p < pairs; ++p)
                        dot[j / 2][p] = vmmlaq_s32(dot[j / 2][p], act[i][4 * k + j][p], vec);
                }
                const uint8x16_t idx = {0, 1, 128, 128, 2, 3, 128, 128, 0, 1, 128, 128, 2, 3, 128, 128};
                const int32x4_t lo = vreinterpretq_s32_u8(
                    vqtbl1q_u8(vreinterpretq_u8_s16(scale[k / 2]), vaddq_u8(idx, vdupq_n_u8(k % 2 * 8))));
                const int32x4_t hi = vreinterpretq_s32_u8(
                    vqtbl1q_u8(vreinterpretq_u8_s16(scale[k / 2]), vaddq_u8(idx, vdupq_n_u8(k % 2 * 8 + 4))));
#pragma clang loop unroll(full)
                for (int p = 0; p < pairs; ++p) {
                    v[p] = vmlaq_s32(v[p], dot[0][p], lo);
                    v[p] = vmlaq_s32(v[p], dot[1][p], hi);
                }
            }
            // 256 * 128 * 9 * 15 < 2^24. Scaling by 1/8 is exact.
            // Keep the original eight FP32 FMAs in increasing block order.
            const uint16x4_t bits = {da, db, da, db};
            const float32x4_t fac = vcvt_f32_f16(vreinterpret_f16_u16(bits));
            for (int p = 0; p < pairs; ++p)
                acc[p] = vfmaq_f32(acc[p], vmulq_f32(yd[i][p], fac), vcvtq_n_f32_s32(v[p], 3));
        }
        for (int p = 0; p < pairs; ++p) {
            vst1_f32(dst[2 * p] + r, vget_low_f32(acc[p]));
            if (2 * p + 1 < count)
                vst1_f32(dst[2 * p + 1] + r, vget_high_f32(acc[p]));
        }
    }
    if (r < nr)
        for (int j = 0; j < count; ++j)
            dst[j][r] = qwen_iq1_m_dot(8, x + 8 * r, (const block_q8_K *)vy[j]);
}
