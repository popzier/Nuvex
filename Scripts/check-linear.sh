#!/bin/bash
# Builds only new simulator objects. Caller supplies a verified check-paging path.
set -euo pipefail
cd "$(dirname "$0")/.."
pg=${1:-}
if [[ $# != 1 || "$pg" != .build/paging-check.* || ! -s "$pg/sources" || ! -x "$pg/depth" ]]; then
    echo '用法  Scripts/check-linear.sh <check-paging 目录>' >&2; exit 2
fi
team=$(sed -n 1p "$pg/sources")
fold=$(sed -n 2p "$pg/sources")
sel=$(sed -n 3p "$pg/sources")
[[ "$team" == .build/depth-check.* && "$fold" == .build/fold-check.* && "$sel" == .build/selection-check.* ]]
head -2 "$pg/sources" | cmp - "$sel/sources"
cmp "$fold/repack.o" "$team/repack.o"
out=$(mktemp -d .build/linear-check.XXXXXXXX)
echo "本次构建 $out"
device=${SIMULATOR_ID:-booted}
src=Scripts/Native/Linear
python3 -B "$src/prepare.py" projection "$team" "$out" benchmark instrumented repack
python3 -B "$src/cpu.py" "$pg" "$out"
compiler=(xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I Tests -I Vendor/include -DQWEN_DEPTH)
link=(Vendor/iphonesimulator/libllama.a -framework Accelerate -framework Foundation)
common=("$fold/packed.o" "$out/repack.o" "${link[@]}")
"${compiler[@]}" Tests/ReplayConv.cpp "$out/test.o" "${common[@]}" -o "$out/conv"
"${compiler[@]}" -DQWEN_WORKER_STOP Tests/ReplayConv.cpp "$out/stop/test.o" "$out/stop/stop.o" "${common[@]}" -o "$out/app-conv"
"${compiler[@]}" -DQWEN_TEST_PAIR -DQWEN_STREAM Tests/DenseRepack.cpp "$out/cpu.o" "$fold/packed.o" "$out/instrumented.o" \
    "${link[@]}" -o "$out/dense"
for test in dense conv app-conv; do
    xcrun simctl spawn "$device" "$PWD/$out/$test"
done
# Independent single-thread reference for the direct interleave, including
# misaligned scratch and too-small scratch fallback.
g=.build/llama.cpp-b13721/ggml/src
inc=(-arch arm64 -march=armv8.2-a+dotprod+fp16+i8mm -O3 -DNDEBUG -I "$src" -I "$team" -I Scripts/Native/Depth
     -I Scripts/Native -I "$g/ggml-cpu" -I "$g" -I "$g/../include")
xcrun --sdk macosx clang -std=gnu11 "${inc[@]}" -c "$g/ggml-cpu/arch/arm/quants.c" -o "$out/ref.o"
xcrun --sdk macosx clang++ -std=c++17 "${inc[@]}" -c "$g/ggml-cpu/arch/arm/repack.cpp" -o "$out/gemv.o"
xcrun --sdk macosx clang++ -std=c++17 "${inc[@]}" -Wl,-dead_strip Tests/HC.cpp "$out/ref.o" "$out/gemv.o" -o "$out/hc"
"$out/hc"
swift=(xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -target arm64-apple-ios17.0-simulator
    -I Vendor/include -I Tests -L Vendor/iphonesimulator -import-objc-header "$out/Interface.h"
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift)
cat "$pg/Interface.h" > "$out/Interface.h"
echo 'void qwen_linear_switch(int mode);' >> "$out/Interface.h"
support=("$fold/packed.o" "$sel/model.o" "$sel/graph.o" -lllama)
"${swift[@]}" -D QWEN_DRAFT_SURVEY "$pg/cpu.o" "$fold/repack.o" "${support[@]}" -o "$out/survey"
"${swift[@]}" -D QWEN_PAGING -D QWEN_LIFT "$pg/cpu.o" "$fold/repack.o" "${support[@]}" -o "$out/base"
"${swift[@]}" -D QWEN_PAGING -D QWEN_LIFT "$out/cpu.o" "$out/repack.o" "${support[@]}" -o "$out/depth"
"${swift[@]}" -D QWEN_PAGING -D QWEN_LIFT "$out/trace.o" "$out/benchmark.o" "${support[@]}" -o "$out/trace"
"${swift[@]}" -D QWEN_RESIDENT -D QWEN_PAGING -D QWEN_LIFT "$out/trace.o" "$out/benchmark.o" "${support[@]}" -o "$out/resident"
cp "$pg/sources" "$out/sources"
echo "$pg" > "$out/paging"
