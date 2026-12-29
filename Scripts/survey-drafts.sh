#!/bin/bash
# Separate diagnostic only. The main model advances exactly one token
# at a time, so all positions can be probed without looking ahead at answers.
set -euo pipefail
cd "$(dirname "$0")/.."
depth=${1:-}
if [[ $# != 1 || "$depth" != .build/depth-check.* || ! -x "$depth/depth" ]]; then
    echo '用法  Scripts/survey-drafts.sh 通过检查的多候选构建目录' >&2
    exit 2
fi
out=$(mktemp -d .build/draft-survey.XXXXXXXX)
echo "记录目录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_DRAFT_SURVEY \
    -target arm64-apple-ios17.0-simulator -I Vendor/include -L Vendor/iphonesimulator \
    -import-objc-header Tests/Depth.h Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift \
    "$depth/cpu.o" "$depth/repack.o" -lllama -o "$out/survey"
for task in code chat; do
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/survey" "$model" 256 dynamic \
        >"$out/$task.json" 2>"$out/$task.log" || { tail -12 "$out/$task.log" >&2; exit 1; }
done
python3 -B Tests/SurveyDrafts.py "$out"
