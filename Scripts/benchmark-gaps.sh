#!/bin/bash
# Test a score-based three-candidate policy on the simulator only.
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:-}
if [[ $# -ne 1 || "$build" != .build/depth-check.* || ! -x "$build/depth" ]] ||
    ! grep -q 'PackedQ5.h' "$build/repack.cpp"; then
    echo '请提供使用新版投影的 Scripts/check-depth.sh 构建目录。' >&2
    exit 2
fi
out=$(mktemp -d .build/gaps.XXXXXXXX)
echo "结果目录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
run() {
    local bin=$1 mode=$2 order=$3 limit=${4:-256}
    local file="$out/$task-$mode-$order" bands=24
    if [[ "$mode" == baseline ]]; then bands=0; fi
    echo "$task $mode $order"
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS="$bands" \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$build/$bin" "$model" "$limit" "$mode" \
        >"$file.json" 2>"$file.log" || { tail -12 "$file.log"; exit 1; }
    if [[ "$mode" != baseline ]]; then
        python3 -B Tests/CompareMTP.py "$ref" "$file.json"
    fi
}
task=chat
ref=Docs/Measurements/sim-dflash-64-baseline.json
run depth feedback warm 64
for task in code chat mixed; do
    case "$task" in
        code) ref=Docs/Measurements/sim-state-code-baseline.json ;;
        chat) ref=Docs/Measurements/sim-dflash-256-baseline.json ;;
        mixed)
            run control baseline 1
            ref="$out/mixed-baseline-1.json"
            ;;
    esac
    run depth dynamic 1
    run depth feedback 1
    run depth feedback 2
    run depth dynamic 2
done
python3 -B Tests/VerifyGaps.py "$out"
