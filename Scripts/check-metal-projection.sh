#!/bin/bash
# A simulator-only Metal experiment on real Qwen4 Q4_Kx8 weights. The target
# remains CPU-only. Compare every score before reporting projection timings.
set -euo pipefail
cd "$(dirname "$0")/.."
depth=${1:-}
if [[ $# -ne 1 || "$depth" != .build/depth-check.* || ! -x "$depth/depth" ]]; then
    echo '用法  Scripts/check-metal-projection.sh 通过检查的多候选构建目录' >&2
    exit 2
fi
src=.build/llama.cpp-b13721/ggml
test=Tests/MetalProjection
out=$(mktemp -d .build/metal-output.XXXXXXXX)
echo "记录目录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
cp "$depth/repack.cpp" "$out/"
patch -f -d "$out" -p1 < "$test/capture.patch"
xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 \
    -O3 -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm \
    -DNDEBUG -DACCELERATE_LAPACK_ILP64 -DACCELERATE_NEW_LAPACK \
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_ACCELERATE -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE \
    -D_DARWIN_C_SOURCE -D_XOPEN_SOURCE=600 -DQWEN_EXTENDED_PAIR \
    -I "$test" -I Tests -I Scripts/Native/Depth -I "$src" -I "$src/src" -I "$src/src/ggml-cpu" -I "$src/include" \
    -c "$out/repack.cpp" -o "$out/capture.o"
xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 \
    -O3 -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -DNDEBUG -I Tests -I Scripts/Native/Depth \
    -I "$src/src" -I "$src/src/ggml-cpu" -I "$src/include" -c "$test/Partition.cpp" -o "$out/partition.o"
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_METAL_PROJECTION \
    -target arm64-apple-ios17.0-simulator -I Vendor/include -I Tests -L Vendor/iphonesimulator \
    -import-objc-header "$test/Capture.h" Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift \
    "$test/Profile.swift" "$depth/cpu.o" "$out/capture.o" "$out/partition.o" -lllama -o "$out/projection"
SIMCTL_CHILD_QWEN_MSL="$PWD/$test/Projection.metal" SIMCTL_CHILD_QWEN_BENCH_SUITE=code \
    SIMCTL_CHILD_QWEN_MTP_BANDS=24 xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/projection" \
    "$model" 256 mtp3 > "$out/code.json" 2>"$out/run.log" || { tail -18 "$out/run.log" >&2; exit 1; }
python3 -B Tests/CompareMTP.py Docs/Measurements/sim-state-code-baseline.json "$out/code.json"
grep '^PROJECTION ' "$out/run.log" | tee "$out/measurement.txt"
