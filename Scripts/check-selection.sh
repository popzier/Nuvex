#!/bin/bash
# Build a simulator-only control and candidate. Check high-coverage QSA
# selections as well as the switch back to layer-specific index scores.
set -euo pipefail
cd "$(dirname "$0")/.."
depth=${1:-}
fold=${2:-}
if [[ $# != 2 || ! -f "$depth/team-mode" || $(cat "$depth/team-mode") != all ||
      "$fold" != .build/fold-check.* || ! -s "$fold/packed.o" || ! -x "$fold/graph" ]] ||
      ! cmp -s "$fold/repack.o" "$depth/repack.o"; then
    echo '用法  Scripts/check-selection.sh <线程实验 all 目录> <check-fold 目录>' >&2
    exit 2
fi
out=$(mktemp -d .build/selection-check.XXXXXXXX)
echo "本次构建 $out"
mkdir "$out/control"
device=${SIMULATOR_ID:-booted}
model=$(python3 -B Scripts/verified-qwen4.py)
xcrun --sdk iphonesimulator swiftc -target arm64-apple-ios17.0-simulator \
    -framework Foundation -framework Metal -framework CoreML Tests/SimulatorDevices.swift -o "$out/devices"
xcrun simctl spawn "$device" "$PWD/$out/devices" > "$out/devices.txt"
python3 -B Scripts/Native/Selection/model.py "$out"
python3 -B Scripts/Native/Selection/audit.py "$depth" "$fold" "$out"
cpp=(xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I "$out" -I Scripts/Native/Selection -I Tests -I Vendor/include)
link=(Vendor/iphonesimulator/libllama.a -framework Accelerate -framework Foundation)
"${cpp[@]}" Tests/WeightedExperts.cpp "${link[@]}" -o "$out/experts"
xcrun simctl spawn "$device" "$PWD/$out/experts" |tee "$out/experts.txt"
common=("$fold/packed.o" "$fold/repack.o")
changes=("$out/model.o" "$out/graph.o")
swift=(xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -target arm64-apple-ios17.0-simulator
    -I Vendor/include -L Vendor/iphonesimulator -import-objc-header Tests/Depth.h
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift "$fold/cpu.o" "${common[@]}")
"${swift[@]}" -lllama -o "$out/control/depth"
"${swift[@]}" "${changes[@]}" -lllama -o "$out/depth"
"${cpp[@]}" Tests/QSABoundary.cpp "$fold/cpu.o" "${common[@]}" "${link[@]}" -o "$out/control/boundary"
"${cpp[@]}" Tests/QSABoundary.cpp "$out/audit.o" "${common[@]}" "${changes[@]}" "${link[@]}" -o "$out/boundary"
trap 'rm -f "$out/scores" "$out/control/scores"' EXIT
for bin in "$out/control" "$out"; do
    xcrun simctl spawn "$device" "$PWD/$bin/boundary" "$model" "$PWD/$bin/scores" \
        >"$bin/steps.txt" 2>"$bin/boundary.log" || { tail -12 "$bin/boundary.log"; exit 1; }
done
cmp "$out/control/steps.txt" "$out/steps.txt"
[[ $(stat -f %z "$out/scores") == $((86 * 248320 * 4)) ]] || {
    echo '词表分数文件大小异常。' >&2
    exit 1
}
cmp "$out/control/scores" "$out/scores"
shasum -a 256 "$out/control/scores" "$out/scores" |awk '{print $1}' > "$out/digests.txt"
grep '^SELECTION|' "$out/boundary.log" > "$out/selection.txt"
python3 -B Tests/VerifySelection.py --boundary "$out"
printf '%s\n' "$depth" "$fold" > "$out/sources"
