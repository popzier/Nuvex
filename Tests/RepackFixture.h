#pragma once
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

static ggml_backend_buffer_type_t repack_type(ggml_backend_t cpu) {
    auto device = ggml_backend_get_device(cpu);
    auto reg = ggml_backend_dev_backend_reg(device);
    auto extras = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
    if (extras) {
        for (auto types = extras(device); types && *types; ++types) {
            if (std::strcmp(ggml_backend_buft_name(*types), "CPU_REPACK") == 0) return *types;
        }
    }
    return nullptr;
}

static void fill_weights(ggml_tensor * weights, std::mt19937 & rng) {
    // Quantize a small bank of distinct rows, then permute them across the
    // full shape to keep the test independent of an FP32 copy of the matrix.
    const int width = int(weights->ne[0]);
    const size_t stride = ggml_row_size(weights->type, width);
    constexpr int bank = 37;
    std::vector<float> values(bank * width);
    for (float & x : values) x = (int(rng() % 1023) - 511) / 512.f;
    std::vector<unsigned char> raw(ggml_nbytes(weights));
    if (ggml_quantize_chunk(weights->type, values.data(), raw.data(), 0, bank, width, nullptr) != bank * stride) {
        throw std::runtime_error("weight quantization failed");
    }
    for (int i = bank; i < weights->ne[1]; ++i) {
        std::memcpy(raw.data() + i * stride, raw.data() + (rng() % bank) * stride, stride);
    }

    // CPU_REPACK requires a full upload in one call. Its CPU allocation
    // exposes transformed bytes directly and intentionally has no get_tensor.
    ggml_backend_tensor_set(weights, raw.data(), 0, raw.size());
    if (!weights->data || std::memcmp(weights->data, raw.data(), raw.size()) == 0) {
        throw std::runtime_error("weight upload left the original layout unchanged");
    }
}

