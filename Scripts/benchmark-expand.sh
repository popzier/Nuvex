#!/bin/bash
# Same simulator binary, two independent cold caches per suite. A/B/B/A.
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:-}
if [[ $# != 1 || "$build" != .build/expand-check.* || ! -x "$build/expand" ]]; then
    echo '请传入 Scripts/check-expand.sh 的构建目录' >&2
    exit 2
fi
out=$(mktemp -d .build/expand-ab.XXXXXXXX)
echo "对照目录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
trial() {
    local task=$1 name=$2 mib=$3 pressure=${4:-0} cap=${5:-256} vm=${6:-drop}
    local path="$out/$task-$name"
    local reference="Docs/Measurements/sim-dflash-$cap-baseline.json"
    case "$task" in
        code) reference=Docs/Measurements/sim-state-code-baseline.json ;;
        mixed) reference=Docs/Measurements/core-gaps/mixed-baseline-1.json ;;
    esac
    echo "$task $name"
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 \
        SIMCTL_CHILD_QWEN_EXPAND_MIB="$mib" SIMCTL_CHILD_QWEN_EXPAND_PRESSURE="$pressure" \
        SIMCTL_CHILD_QWEN_EXPAND_VM="$vm" SIMCTL_CHILD_QWEN_EXPAND_PLANES=3 SIMCTL_CHILD_QWEN_EXPAND_THRESHOLD=2 \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$build/expand" "$model" "$cap" dynamic \
        >"$path.json" 2>"$path.log" || { tail -16 "$path.log"; exit 1; }
    python3 -B Tests/CompareMTP.py "$reference" "$path.json"
}
trial chat warm 768 0 64
for task in code chat mixed; do
    trial "$task" off-1 0
    trial "$task" on-1 768
    trial "$task" on-2 768
    trial "$task" off-2 0
done
# Independent stress cases. Reclaim while continuing the same generation.
for size in 256 768 2048; do trial code "drop-$size" "$size" 128; done
# Distinguish making a cache reclaimable from actively discarding its pages.
for size in 768 2048; do
    trial code "volatile-$size" "$size" 128 256 volatile
    trial code "empty-$size" "$size" 128 256 empty
done
python3 -B Tests/VerifyExpand.py "$out"
