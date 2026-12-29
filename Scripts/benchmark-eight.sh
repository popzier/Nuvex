#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
bin=${1:-}
if [[ $# != 1 || "$bin" != .build/eight-check.* || ! -x "$bin/depth" || ! -x "$bin/control/depth" ]] ||
    cmp -s "$bin/depth" "$bin/control/depth"; then
    echo '用法  Scripts/benchmark-eight.sh <check-eight 目录>' >&2
    exit 2
fi
out=$(mktemp -d .build/eight-benchmark.XXXXXXXX)
echo "本轮数据 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
trial() {
    local mode=$1 suite=$2 number=$3 limit=$4
    local file=$out/$mode-$suite-$number runner=$bin/depth
    local reference=Docs/Measurements/sim-dflash-$limit-baseline.json
    if [[ $mode == base ]]; then runner=$bin/control/depth; fi
    if [[ $suite == code ]]; then reference=Docs/Measurements/sim-state-code-baseline.json; fi
    SIMCTL_CHILD_QWEN_MTP_BANDS=24 SIMCTL_CHILD_QWEN_BENCH_SUITE="$suite" \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$runner" "$model" "$limit" mtp7 \
        > "$file.json" 2> "$file.log" || { tail -12 "$file.log"; exit 1; }
    python3 -B Tests/CompareMTP.py "$reference" "$file.json"
}
trial all chat warm 64
trial base chat warm 64
for suite in code chat; do
    trial base "$suite" 1 256
    trial all "$suite" 1 256
    trial all "$suite" 2 256
    trial base "$suite" 2 256
done
python3 -B Tests/VerifyEight.py "$out"
