#!/bin/bash
# A single simulator executable tests the same 24-band NextN head using
# different lookahead limits. All comparisons include real target verification.
set -euo pipefail
cd "$(dirname "$0")/.."
wide=${1:-}
if [[ $# != 1 || "$wide" != .build/depth-check.* || ! -x "$wide/depth" ]] ||
    ! grep -q 'qwen_wide_enabled' "$wide/repack.cpp"; then
    echo '请使用 Scripts/check-depth.sh --wide 生成测试目录。' >&2
    exit 2
fi
out=$(mktemp -d .build/wide-ab.XXXXXXXX)
echo "对照目录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
trial() {
    local task=$1 mode=$2 round=$3 cap=${4:-256}
    local path="$out/$task-$mode-$round"
    local reference="Docs/Measurements/sim-dflash-$cap-baseline.json"
    if [[ "$task" == code ]]; then reference=Docs/Measurements/sim-state-code-baseline.json; fi
    echo "$task $mode $round"
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$wide/depth" "$model" "$cap" "$mode" \
        >"$path.json" 2>"$path.log" || { tail -16 "$path.log"; exit 1; }
    python3 -B Tests/CompareMTP.py "$reference" "$path.json"
}
trial chat dynamic7 warm 64
for mode in dynamic dynamic5 dynamic7; do trial code "$mode" 1; done
for mode in dynamic7 dynamic5 dynamic; do trial code "$mode" 2; done
# The survey predicts very few long proposals here. Check for a regression
# when the model reserves a larger rollback window but rarely needs it.
for mode in dynamic dynamic7 dynamic5; do trial chat "$mode" 1; done
python3 -B Tests/VerifyWide.py "$out"
