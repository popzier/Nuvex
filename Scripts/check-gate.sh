#!/bin/bash
# Build only for arm64 iOS Simulator. Verify expf on the target runtime
# before benchmarking the vector version or linking it into the test App.
set -euo pipefail
cd "$(dirname "$0")/.."
linear=${1:-}
if [[ $# != 1 || "$linear" != .build/linear-check.* || ! -x "$linear/depth" || ! -s "$linear/repack.o" ]]; then
    echo '用法  Scripts/check-gate.sh <check-linear 目录>' >&2; exit 2
fi
out=$(mktemp -d .build/gate-check.XXXXXXXX)
echo "本次构建 $out"
fold=$(sed -n 2p "$linear/sources")
sel=$(sed -n 3p "$linear/sources")
cmp "$linear/sources" "$(cat "$linear/paging")/sources"
head -2 "$linear/sources" | cmp - "$sel/sources"
device=${SIMULATOR_ID:-booted}
src=Scripts/Native/Gate
cflags=(-O3 -arch arm64 -mios-simulator-version-min=17.0 -march=armv8.2-a+dotprod+fp16+i8mm)
xcrun --sdk iphonesimulator clang "${cflags[@]}" -I "$src" Tests/GateExp.c -o "$out/sweep"
xcrun simctl spawn "$device" "$PWD/$out/sweep" |tee "$out/exp.txt"
python3 -B "$src/prepare.py" "$linear" "$out"
xcrun --sdk iphonesimulator clang++ "${cflags[@]}" -std=c++17 -I Vendor/include Tests/GateOps.cpp     "$out/test.o" "$fold/packed.o" "$linear/repack.o" Vendor/iphonesimulator/libllama.a     -framework Foundation -framework Accelerate -o "$out/ops"
xcrun simctl spawn "$device" "$PWD/$out/ops" |tee "$out/ops.txt"
swift=(xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_PAGING -D QWEN_LIFT -target arm64-apple-ios17.0-simulator
    -I Vendor/include -I Tests -L Vendor/iphonesimulator -import-objc-header "$out/Interface.h"
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift "$fold/packed.o" "$linear/repack.o" "$sel/model.o" "$sel/graph.o" -lllama)
"${swift[@]}" -D QWEN_GATE_TRIAL -D QWEN_RESIDENT "$out/trial.o" -o "$out/resident"
for target in before after cpu; do
    name=$target
    if [[ "$name" == cpu ]]; then name=depth; fi
    "${swift[@]}" "$out/$target.o" -o "$out/$name"
done
