#!/bin/bash
# Main-model verification only. Each trial is a separate simulator process.
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:-}
if [[ $# != 1 || "$build" != .build/paging-check.* || ! -s "$build/sources" || ! -x "$build/depth" ]]; then
    echo '用法  Scripts/benchmark-paging.sh <check-paging 目录>' >&2
    exit 2
fi
out=$(mktemp -d .build/bench-paging.XXXXXXXX)
echo "本次记录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
run_trial() {
    local mode=$1 task=$2 turn=$3 base=Docs/Measurements/sim-state-code-baseline.json
    local f="$out/$mode-$task-$turn"
    if [[ "$task" == chat ]]; then base=Docs/Measurements/sim-dflash-256-baseline.json; fi
    echo "$mode-$task-$turn" | tee -a "$out/order.txt"
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 SIMCTL_CHILD_QWEN_PAGING="$mode" \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$build/depth" "$model" 256 dynamic \
        >"$f.json" 2>"$f.log" || { tail -12 "$f.log"; exit 1; }
    python3 -B Tests/CompareMTP.py "$base" "$f.json"
    python3 -B Tests/VerifyPaging.py --mode "$mode" "$f.json" > "$f.stats"
}
for mode in off hint down; do run_trial "$mode" code 1; done
for mode in down hint off; do run_trial "$mode" chat 1; done
for mode in off hint down; do run_trial "$mode" chat 2; done
for mode in down hint off; do run_trial "$mode" code 2; done
for mode in rank touch auto; do run_trial "$mode" code other; done
for mode in auto touch rank; do run_trial "$mode" chat other; done
python3 -B Tests/ReportPaging.py "$out"
