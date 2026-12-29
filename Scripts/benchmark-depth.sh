#!/bin/bash
# One simulator process at a time. Compare to new greedy baselines from the
# unmodified archive and alternate the single-step and variable-depth runs.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 ]]; then echo '用法  Scripts/benchmark-depth.sh [已检查的构建目录]' >&2; exit 2; fi
if [[ $# -eq 0 ]]; then
    out=$(Scripts/check-depth.sh | tee /dev/stderr | tail -1 | awk '{print $NF}')
else
    out=$1
fi
[[ "$out" == .build/depth-check.* && -x "$out/depth" && -x "$out/control" ]] ||
    { echo '请使用 Scripts/check-depth.sh 生成的目录。' >&2; exit 1; }
results=$(mktemp -d .build/depth-results.XXXXXXXX)
echo "结果目录 $results"
model=$(python3 -B Scripts/verified-qwen4.py)
run() {
    local bin=$1 policy=$2 tag=$3 cap=${4:-256}
    local record="$results/$suite-$tag"
    local bands=24
    if [[ "$policy" == baseline ]]; then bands=0; fi
    echo "运行 $record"
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$suite" SIMCTL_CHILD_QWEN_MTP_BANDS="$bands" \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/$bin" "$model" "$cap" "$policy" \
        > "$record.json" 2>"$record.log" || { tail -20 "$record.log" >&2; exit 1; }
    if [[ "$policy" != baseline && "$cap" == 256 ]]; then
        python3 -B Tests/CompareMTP.py "$results/$suite-baseline.json" "$record.json"
    fi
}
for suite in code chat; do
    run control baseline baseline
    run control mtp warm-control 64
    run depth dynamic warm-depth 64
    run control mtp mtp-1
    run depth dynamic dynamic-1
    run depth dynamic dynamic-2
    run control mtp mtp-2
    run depth mtp3 mtp3
done
python3 -B Tests/CompareDepth.py "$results"
