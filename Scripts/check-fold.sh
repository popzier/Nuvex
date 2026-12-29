#!/bin/bash
# Use the isolated eight-worker depth build. Do not alter either static library.
set -euo pipefail
cd "$(dirname "$0")/.."
depth=${1:-}
if [[ $# != 1 || ! -f "$depth/team-mode" || $(cat "$depth/team-mode") != all || ! -f "$depth/repack.o" || ! -f "$depth/FloatPair.h" ]] ||
    ! grep -q '^#define QWEN_DELTA_NO_SCRATCH ' "$depth/ggml-cpu.c" ||
    grep -q '^#define QWEN_WIDE ' "$depth/ggml-cpu.c"; then
    echo '用法  Scripts/check-fold.sh <Scripts/check-depth.sh 线程实验 all 构建目录>' >&2
    exit 2
fi
out=$(mktemp -d .build/fold-check.XXXXXXXX)
echo "本次检查 $out"
python3 -B Scripts/Native/Fold/prepare.py "$out" "$depth"
objects=("$out/cpu.o" "$out/packed.o" "$out/repack.o")
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_EXPAND \
    -target arm64-apple-ios17.0-simulator -I Vendor/include -L Vendor/iphonesimulator \
    -import-objc-header Tests/Expand.h Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift \
    "${objects[@]}" -lllama -o "$out/expand"
Scripts/check-expanded-tiles.sh --fold "$out"
model=$(python3 -B Scripts/verified-qwen4.py)
xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3 \
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I Tests -I Vendor/include -DQWEN_FOLD -DQWEN_EXPAND \
    Tests/ReplayExperts.cpp "${objects[@]}" Vendor/iphonesimulator/libllama.a \
    -framework Accelerate -framework Foundation -o "$out/graph"
for rows in 2 3 4; do
    xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/graph" "$model" \
        "$PWD/Docs/Measurements/expert-routes/code.txt" "$rows"
done
echo "编译及测试通过 $out"
