#!/bin/bash
# Dynamic MTP. Profile every main-model verification, including one-row
# tails and rejected proposals, in a process separate from timing runs.
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:-}
if [[ $# != 1 || "$build" != .build/paging-check.* || ! -s "$build/sources" || ! -x "$build/depth" ]]; then
    echo '用法  Scripts/profile-paging.sh <check-paging 目录>' >&2
    exit 2
fi
team=$(sed -n 1p "$build/sources")
fold=$(sed -n 2p "$build/sources")
sel=$(sed -n 3p "$build/sources")
[[ "$team" == .build/depth-check.* && "$fold" == .build/fold-check.* && "$sel" == .build/selection-check.* ]]
head -2 "$build/sources" | cmp - "$sel/sources"
out=$(mktemp -d .build/paging-trace.XXXXXXXX)
echo "本次采样 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
python3 -B Scripts/Native/Paging/prepare.py --profile "$team" "$fold" "$out"
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_PAGING -target arm64-apple-ios17.0-simulator \
    -I Vendor/include -I Tests -L Vendor/iphonesimulator -import-objc-header "$build/Interface.h" \
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift "$out/cpu.o" "$fold/packed.o" "$fold/repack.o" "$sel/model.o" "$sel/graph.o" \
    -lllama -o "$out/depth"
for task in code chat; do
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 SIMCTL_CHILD_QWEN_PAGING=down \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/depth" "$model" 256 dynamic \
        > "$out/$task.json" 2> "$out/$task.log" || { tail -12 "$out/$task.log"; exit 1; }
    grep '^DYNAMIC_GRAPH|' "$out/$task.log" > "$out/$task.txt"
done
python3 -B Tests/ReportDynamic.py "$out"
