#!/bin/bash
# Standalone arm64 simulator experiment. No changes to the installed App or GGUF.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${SIMULATOR_ID:-booted}
src=.build/llama.cpp-b13721/ggml
cpu=$src/src/ggml-cpu
control=.build/lib-iphonesimulator/repack-all-experts.cpp
if ! grep -qs 'constexpr bool q8pair' "$control" ||
    [[ "$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)" != 1 ]]; then
    echo '请先在支持 I8MM 的 Mac 上按默认配置构建模拟器库。' >&2
    exit 1
fi
model=$(python3 -B Scripts/verified-qwen4.py)
d=$(mktemp -d .build/mtp-layout.XXXXXXXX)
echo "实验目录 $d"
unset SIMCTL_CHILD_QWEN_NO_POOL SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER
cp "$control" "$d/mapped.cpp"
patch -f "$d/mapped.cpp" < Scripts/Native/mtp-mapped.patch
compiler=(xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0
    -O3 -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I "$src" -I "$src/src" -I "$cpu" -I "$src/include"
    -DNDEBUG -DACCELERATE_LAPACK_ILP64 -DACCELERATE_NEW_LAPACK -DGGML_SCHED_MAX_COPIES=4
    -DGGML_USE_ACCELERATE -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE -D_DARWIN_C_SOURCE -D_XOPEN_SOURCE=600)
swift=(xcrun --sdk iphonesimulator swiftc -O -D DEBUG -target arm64-apple-ios17.0-simulator
    -I Vendor/include -L Vendor/iphonesimulator Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift
    Tests/MemorySnapshot.swift Tests/PredictionMemory.swift)
for kind in repack mapped; do
    file="$control"
    if [[ $kind == mapped ]]; then file="$d/mapped.cpp"; fi
    "${compiler[@]}" -c "$file" -o "$d/$kind.o"
    "${swift[@]}" "$d/$kind.o" -lllama -o "$d/$kind"
done
run() {
    local out="$d/mtp-layout-$1-$2"
    echo "$1 $2"
    xcrun simctl spawn "$device" "$PWD/$d/$1" "$model" >"$out.json" 2>"$out.log" ||
        { tail -10 "$out.log"; exit 1; }
    python3 -B Tests/CompareAnswers.py --tokens Docs/Measurements/app-mtp-code-plain-2.json "$out.json"
    grep 'CPU_REPACK model buffer size' "$out.log"
    local n
    n=$(grep -cE 'repack tensor blk\.40\.ffn_(up|down|gate)_exps\.weight' "$out.log" || :)
    if [[ "$1" == repack ]]; then [[ "$n" == 3 ]]; else [[ "$n" == 0 ]]; fi
}
run repack 1
run mapped 1
run mapped 2
run repack 2
python3 -B Tests/CheckPredictionLayout.py "$d/mtp-layout-repack-1.log" "$d/mtp-layout-mapped-1.log" --save "$d"
python3 -B Tests/CheckPredictionLayout.py "$d/mtp-layout-repack-2.log" "$d/mtp-layout-mapped-2.log"
python3 -B Tests/VerifyPredictionMemory.py "$d"
