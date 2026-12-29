#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
src=.build/llama.cpp-b13721/ggml
cpu="$src/src/ggml-cpu"
if ! grep -q 'qwen_sim_active_mask' "$cpu/repack.cpp"; then
    echo '请先运行 Scripts/build-llama.sh iphonesimulator 构建带动态草稿词表的版本。' >&2
    exit 1
fi
if [[ "${SIM_I8MM:-1}" != 1 || "$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)" != 1 ]]; then
    echo '动态草稿投影的逐项验证需要支持 I8MM 的 Mac 和启用了 I8MM 的模拟器构建。' >&2
    exit 1
fi
arch=armv8.2-a+dotprod+fp16+i8mm
compiler=(xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0
          -O3 -std=c++17 -march="$arch" -I "$src" -I "$src/src" -I "$cpu" -I "$src/include")
"${compiler[@]}" -DNDEBUG -DACCELERATE_LAPACK_ILP64 -DACCELERATE_NEW_LAPACK \
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_ACCELERATE -DGGML_USE_CPU_REPACK \
    -DGGML_USE_LLAMAFILE -D_DARWIN_C_SOURCE -D_XOPEN_SOURCE=600 \
    -Dqwen_sim_active_mask=test_active_mask -c "$cpu/repack.cpp" -o .build/test-projection.o
"${compiler[@]}" Tests/DraftProjection.cpp .build/test-projection.o Vendor/iphonesimulator/libllama.a \
    -framework Accelerate -framework Foundation -o .build/test-projection
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/test-projection"
