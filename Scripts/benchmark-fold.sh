#!/bin/bash
# All measurements run in separate processes in mirrored order.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 2 || ! -x "$1/depth" || ! -f "$1/team-mode" || $(cat "$1/team-mode") != all ||
      ! -x "$2/expand" || ! -f "$2/graph" || "$2" != .build/fold-check.* ]] ||
      ! cmp -s "$1/repack.o" "$2/repack.o"; then
    echo '用法  Scripts/benchmark-fold.sh <线程实验 all 构建目录> <check-fold 构建目录>' >&2
    exit 2
fi
base=$1
new=$2
out=$(mktemp -d .build/fold-ab.XXXXXXXX)
echo "对照目录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
python3 -B Scripts/weight-budget.py --json > "$out/weights.json"
trial(){
    local task=$1 mode=$2 turn=$3 limit=${4:-256} pressure=${5:-0} vm=${6:-drop}
    local path=$out/$mode-$task-$turn size=0 binary=$new/expand
    local ref=Docs/Measurements/sim-dflash-$limit-baseline.json
    if [[ $mode == base ]]; then binary=$base/depth; fi
    if [[ $mode == fold ]]; then size=256; fi
    if [[ $task == code ]]; then ref=Docs/Measurements/sim-state-code-baseline.json; fi
    echo "$mode $task $turn"
    SIMCTL_CHILD_QWEN_MTP_BANDS=24 SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" \
    SIMCTL_CHILD_QWEN_EXPAND_MIB="$size" SIMCTL_CHILD_QWEN_EXPAND_PLANES=1 SIMCTL_CHILD_QWEN_EXPAND_THRESHOLD=4 \
    SIMCTL_CHILD_QWEN_EXPAND_PRESSURE="$pressure" SIMCTL_CHILD_QWEN_EXPAND_VM="$vm" \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$binary" "$model" "$limit" dynamic \
        >"$path.json" 2>"$path.log" || { tail -12 "$path.log"; exit 1; }
    python3 -B Tests/CompareMTP.py "$ref" "$path.json"
}
trial chat fold warm 64
trial chat base warm 64
for task in code chat; do
    for mode in base all fold; do trial "$task" "$mode" 1; done
    for mode in fold all base; do trial "$task" "$mode" 2; done
done
trial code fold drop 256 128
trial code fold empty 256 128 empty
python3 -B Tests/VerifyFold.py "$out"
