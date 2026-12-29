#!/bin/bash
# Compare one shared packed input per projection to the existing per-task
# interleave. The generated sources and both runners stay under .build.
set -euo pipefail
cd "$(dirname "$0")/.."
depth=${1:-}
fold=${2:-}
if [[ $# != 2 || ! -f "$depth/team-mode" || $(cat "$depth/team-mode") != all ||
      "$fold" != .build/fold-check.* || ! -f "$fold/packed.o" || ! -x "$fold/graph" ]] ||
      ! cmp -s "$fold/repack.o" "$depth/repack.o"; then
    echo '用法  Scripts/check-stream.sh <线程实验 all 目录> <check-fold 目录>' >&2
    exit 2
fi
out=$(mktemp -d .build/stream-check.XXXXXXXX)
echo "本次构建 $out"
mkdir "$out/control"
cp "$depth"/{MultiQ4.h,PackedQ5.h,PackedQ8.h,repack.cpp} "$out/"
patch -F0 -f -d "$out" -p1 < Scripts/Native/Stream/shared.patch
python3 -B Scripts/Native/Stream/build.py "$depth" "$out" instrumented repack benchmark
common=("$fold/cpu.o" "$fold/packed.o")
compiler=(xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I Tests -I Vendor/include -DQWEN_DEPTH)
link=(Vendor/iphonesimulator/libllama.a -framework Accelerate -framework Foundation)
"${compiler[@]}" -DQWEN_TEST_PAIR -DQWEN_STREAM Tests/DenseRepack.cpp "${common[@]}" "$out/instrumented.o" \
    "${link[@]}" -o "$out/dense"
"${compiler[@]}" Tests/ReplayDense.cpp "${common[@]}" "$out/benchmark.o" "${link[@]}" -o "$out/replay"
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/dense"
swift=(xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -target arm64-apple-ios17.0-simulator
    -I Vendor/include -L Vendor/iphonesimulator -import-objc-header Tests/Depth.h
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift "${common[@]}")
"${swift[@]}" "$fold/repack.o" -lllama -o "$out/control/depth"
"${swift[@]}" "$out/repack.o" -lllama -o "$out/depth"
model=$(python3 -B Scripts/verified-qwen4.py)
awk -F'|' '$1=="OP_TIME" && $3=="MUL_MAT" && ($6=="q4_K" || $6=="q5_K" || $6=="q8_0"){print $5}' \
    Docs/Measurements/team-engine/team.txt > "$out/names"
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/replay" "$model" "$PWD/$out/names" 24 \
    > "$out/dense.txt" 2>"$out/replay.log" || { tail -8 "$out/replay.log"; exit 1; }
grep ' full ' "$out/dense.txt"
printf '%s\n' "$depth" "$fold" > "$out/sources"
