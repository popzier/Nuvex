#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:-}
stage=${2:-}
if [[ $# != 2 || "$build" != .build/gate-check.* || ! -x "$build/resident" || ! -s "$build/ops.txt" ]]; then
    echo '用法  Scripts/benchmark-gate.sh <check-gate 目录> profile|resident|signs' >&2; exit 2
fi
device=${SIMULATOR_ID:-booted}
linear=$(cat "$build/linear")
cmp "$build/sources" "$linear/sources"
out=$(mktemp -d .build/bench-gate.XXXXXXXX)
echo "本次记录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
case "$stage" in
    signs)
        python3 -B Scripts/Native/Gate/signs.py "$linear" "$out"
        for name in code-2 code-3 code-4 chat-2; do
            task=${name%-*}
            xcrun simctl spawn "$device" "$PWD/$out/replay" "$model" "$PWD/Docs/Measurements/expert-routes/$task.txt"                 "${name#*-}" 24 0 1 > "$out/$name.txt" 2>"$out/$name.log" || { tail -8 "$out/$name.log";exit 1; }
        done
        python3 -B Tests/ReportGate.py signs "$out"
        exit ;;
    profile) jobs=(before after) ;;
    resident) jobs=(resident) ;;
    *) echo '仅支持 profile、resident 或 signs' >&2; exit 2 ;;
esac
for run in "${jobs[@]}"; do
    mkdir -p "$out/$run"
    ext=json
    if [[ "$run" == resident ]]; then ext=jsonl; fi
    for task in code chat; do
        log=$out/$run/$task
        echo "$run $task"
        SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 SIMCTL_CHILD_QWEN_PAGING=off SIMCTL_CHILD_QWEN_LIFT=1             xcrun simctl spawn "$device" "$PWD/$build/$run" "$model" 256 dynamic             > "$log.$ext" 2> "$log.log" || { tail -10 "$log.log";exit 1; }
        if [[ "$run" == resident ]]; then
            grep '^GATE|' "$log.log" > "$log.txt"
        else
            grep -E '^DYNAMIC_(GRAPH|OP)\|' "$log.log" > "$log.txt"
        fi
    done
done
python3 -B Tests/ReportGate.py "$stage" "$out"
