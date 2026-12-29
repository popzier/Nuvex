#pragma once
#include <math.h>
#include <stdint.h>

// Prediction only. Read 256 corrected logits and write eight distinct IDs.
// Equal scores prefer the lower ID. Treat NaNs as negative infinity.
static inline void qwen_rank_top8_scalar(const float *scores, int *out) {
    float best[8];
    for (int i = 0; i < 256; ++i) {
        float x = scores[i];
        int j;
        if (i < 8) {
            if (isnan(x)) x = -INFINITY;
            j = i;
        } else {
            if (!(x > best[7])) continue;
            j = 7;
        }
        while (j > 0 && x > best[j - 1]) {
            best[j] = best[j - 1];
            out[j] = out[j - 1];
            --j;
        }
        best[j] = x;
        out[j] = i;
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(QWEN_RANK_SCALAR)
#include <arm_neon.h>

static inline float qwen_rank_max16(const float *p) {
    const float32x4_t a = vmaxq_f32(vld1q_f32(p), vld1q_f32(p + 4));
    const float32x4_t b = vmaxq_f32(vld1q_f32(p + 8), vld1q_f32(p + 12));
    return vmaxvq_f32(vmaxq_f32(a, b));
}

// Find the first occurrence of the known maximum. Pack each lane's
// all-zero/all-one equality mask into four consecutive bits in ID order.
static inline int qwen_rank_arg16(const float *p, float value) {
    const float32x4_t t = vdupq_n_f32(value);
    const uint16x8_t a = vcombine_u16(vmovn_u32(vceqq_f32(vld1q_f32(p), t)),
                                     vmovn_u32(vceqq_f32(vld1q_f32(p + 4), t)));
    const uint16x8_t b = vcombine_u16(vmovn_u32(vceqq_f32(vld1q_f32(p + 8), t)),
                                     vmovn_u32(vceqq_f32(vld1q_f32(p + 12), t)));
    const uint8x16_t mask = vcombine_u8(vmovn_u16(a), vmovn_u16(b));
    const uint8x8_t nibbles = vshrn_n_u16(vreinterpretq_u16_u8(mask), 4);
    const uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(nibbles), 0);
    return bits ? __builtin_ctzll(bits) / 4 : -1;
}
#endif

static inline void qwen_rank_top8(const float *scores, int *out) {
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(QWEN_RANK_SCALAR)
    // Keep the maximum of each group and update only the winning group.
    float data[256], maxima[16];
    for (int i = 0; i < 256; i += 4) {
        const float32x4_t x = vld1q_f32(scores + i);
        vst1q_f32(data + i, vbslq_f32(vceqq_f32(x, x), x, vdupq_n_f32(-INFINITY)));
    }
    for (int j = 0; j < 16; ++j) maxima[j] = qwen_rank_max16(data + 16*j);
    for (int i = 0; i < 8; ++i) {
        const float value = qwen_rank_max16(maxima);
        // When only -Inf remains the removed IDs cannot be distinguished.
        if (!(value > -INFINITY)) break;
        const int j = qwen_rank_arg16(maxima, value);
        if (j < 0) break;
        const int pos = qwen_rank_arg16(data + 16*j, value);
        if (pos < 0) break;
        out[i] = 16*j + pos;
        if (i == 7) return;
        data[out[i]] = -INFINITY;
        maxima[j] = qwen_rank_max16(data + 16*j);
    }
#endif
    qwen_rank_top8_scalar(scores, out);
}

// Merge the top eight of 1..4 consecutive rows. Best rank first guarantees
// each row's top d are covered when limit >= rows*d, d <= 8. Within a rank
// prefer more rows, then smaller rank sum, then earlier row. No global state.
static inline int qwen_rank_experts(const float *scores, int rows, int limit, int *out) {
    if (!scores || !out || rows < 1 || rows > 4 || limit <= 0) return 0;
    if (limit > 16) limit = 16;
    int ids[4][8];
    if (rows == 1) {
        qwen_rank_top8(scores, ids[0]);
        const int n = limit < 8 ? limit : 8;
        for (int i = 0; i < n; ++i) out[i] = ids[0][i];
        return n;
    }

    // One extra row outweighs any rank differences (4*7 < 32).
    // Zero means absent or already queued. Maximum score is 4*32.
    uint8_t support[256] = {0};
    for (int r = 0; r < rows; ++r) {
        qwen_rank_top8(scores + 256*r, ids[r]);
        for (int j = 0; j < 8; ++j) support[ids[r][j]] += 32 - j;
    }
    int n = 0;
    for (int j = 0; j < 8 && n < limit; ++j) {
        int keys[4], group[4], size = 0;
        for (int r = 0; r < rows; ++r) {
            const int id = ids[r][j], key = support[id];
            if (!key) continue;
            support[id] = 0;
            int i = size++;
            while (i && key > keys[i - 1]) {
                keys[i] = keys[i - 1];
                group[i] = group[i - 1];
                --i;
            }
            keys[i] = key;
            group[i] = id;
        }
        for (int i = 0; i < size && n < limit; ++i) out[n++] = group[i];
    }
    return n;
}
