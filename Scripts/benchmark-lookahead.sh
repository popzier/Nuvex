#!/bin/bash
# Standalone iOS simulator experiment. The App is never linked with the page reader.
set -euo pipefail
cd "$(dirname "$0")/.."
budget=${QWEN_LES_K:-4}
[[ "$budget" =~ ^[0-8]$ ]] || { echo 'QWEN_LES_K 应为 0 至 8。' >&2; exit 2; }
src=.build/llama.cpp-b13721/ggml
cpu="$src/src/ggml-cpu"
if ! grep -qs 'qwen_gate_up(' "$cpu/ggml-cpu.c"; then
    echo '请先按默认设置运行 Scripts/build-llama.sh iphonesimulator。' >&2
    exit 1
fi
arch=armv8.2-a+dotprod+fp16
if [[ "${SIM_I8MM:-$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)}" == 1 ]]; then
    arch+=+i8mm
fi
cp "$cpu/ggml-cpu.c" .build/lookahead.c
patch -f .build/lookahead.c < Scripts/Native/lookahead.patch
xcrun --sdk iphonesimulator clang -arch arm64 -mios-simulator-version-min=17.0 \
    -O3 -std=gnu11 -march="$arch" -I Tests -I Scripts/Native \
    -I "$src" -I "$src/src" -I "$cpu" -I "$src/include" \
    -DNDEBUG -DACCELERATE_LAPACK_ILP64 -DACCELERATE_NEW_LAPACK \
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_ACCELERATE -DGGML_USE_CPU_REPACK \
    -DGGML_USE_LLAMAFILE -D_DARWIN_C_SOURCE -D_XOPEN_SOURCE=600 \
    -c .build/lookahead.c -o .build/lookahead.o
export QWEN_SIM_LOOKAHEAD=1 QWEN_LES_K="$budget"
exec Scripts/benchmark-mtp.sh "$@"
