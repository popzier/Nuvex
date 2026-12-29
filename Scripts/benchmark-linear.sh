#!/bin/bash
# Run one stage at a time. All model calls are local to an ARM64 simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:-}
stage=${2:-}
if [[ $# != 2 || "$build" != .build/linear-check.* || ! -x "$build/depth" || ! -s "$build/paging" ]]; then
    echo '用法  Scripts/benchmark-linear.sh <check-linear 目录> tiles|chunks|projection|probes|engine|held|resident|trace' >&2; exit 2
fi
pg=$(cat "$build/paging")
cmp "$pg/sources" "$build/sources"
team=$(sed -n 1p "$build/sources")
fold=$(sed -n 2p "$build/sources")
device=${SIMULATOR_ID:-booted}
out=$(mktemp -d .build/bench-linear.XXXXXXXX)
echo "本次记录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
trial() {
    local mode=$1 task=$2 tag=$3 limit=256 runner=base toggle=1 ref
    case "$task" in
        code) ref=sim-state-code-baseline ;;
        chat) ref=sim-dflash-256-baseline ;;
        mixed) ref=core-gaps/mixed-baseline-1 ;;
        languages) ref=draft-app/lang-base; limit=128 ;;
    esac
    if [[ "$mode" == new ]]; then runner=depth; fi
    if [[ "$mode" == trace ]]; then runner=trace; fi
    if [[ "$mode" == base ]]; then toggle=0; fi
    local f="$out/$tag-$task"
    echo "$tag-$task" |tee -a "$out/order.txt"
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 SIMCTL_CHILD_QWEN_PAGING=off SIMCTL_CHILD_QWEN_LIFT="$toggle" \
       xcrun simctl spawn "$device" "$PWD/$build/$runner" "$model" "$limit" dynamic > "$f.json" 2> "$f.log" || { tail -10 "$f.log"; exit 1; }
    python3 -B Tests/VerifyPaging.py --mode off "$f.json" >"$f.stats"
    python3 -B Tests/CompareMTP.py "Docs/Measurements/$ref.json" "$f.json"
    if [[ "$mode" == trace ]]; then grep '^LINEAR|' "$f.log" > "$f.txt"; fi
}
case "$stage" in
    tiles|chunks|projection)
        flags=(-DQWEN_LINEAR_TRIAL)
        rounds=24
        if [[ "$stage" == tiles ]]; then rounds=16; fi
        if [[ "$stage" == projection ]]; then
            flags+=(-DQWEN_LINEAR_COMBINED)
            object=$build/benchmark.o
        else
            python3 -B Scripts/Native/Linear/prepare.py "$stage" "$team" "$out" benchmark
            object=$out/benchmark.o
        fi
        xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3 \
            -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I Tests -I Vendor/include -DQWEN_DEPTH \
            "${flags[@]}" Tests/ReplayDense.cpp "$fold/cpu.o" "$fold/packed.o" "$object" \
            Vendor/iphonesimulator/libllama.a -framework Accelerate -framework Foundation -o "$out/replay"
        awk -F'|' '$1=="OP_TIME" && $3=="MUL_MAT" && ($6=="q4_K" || $6=="q5_K" || $6=="q8_0"){print $5}' \
            Docs/Measurements/team-engine/team.txt > "$out/names"
        xcrun simctl spawn "$device" "$PWD/$out/replay" "$model" "$PWD/$out/names" "$rounds" \
            > "$out/$stage.txt" 2>"$out/replay.log" || { tail -10 "$out/replay.log";exit 1; }
        grep 'shape full' "$out/$stage.txt" ;;
    probes)
        for task in chat code; do
            SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 SIMCTL_CHILD_QWEN_PAGING=off \
                xcrun simctl spawn "$device" "$PWD/$build/survey" "$model" 256 dynamic \
                > "$out/$task.json" 2>"$out/$task.log" || { tail -10 "$out/$task.log";exit 1; }
        done
        python3 -B Tests/ReplayCandidates.py --folder "$out" --profile chat code ;;
    engine)
        trial lift chat lift; trial lift code lift
        trial base code base; trial base chat base
        trial new chat new; trial new code new ;;
    trace)
        trial trace chat trace; trial trace code trace ;;
    resident)
        for task in code chat; do
            echo "$task"
            SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 SIMCTL_CHILD_QWEN_PAGING=off SIMCTL_CHILD_QWEN_LIFT=1 \
                xcrun simctl spawn "$device" "$PWD/$build/resident" "$model" 256 dynamic \
                > "$out/$task.jsonl" 2> "$out/$task.log" || { tail -10 "$out/$task.log"; exit 1; }
            grep '^LINEAR|' "$out/$task.log" > "$out/$task.txt"
        done
        python3 -B Tests/ReportResident.py "$out" ;;
    held)
        trial base mixed base; trial new mixed new
        trial new languages new; trial base languages base ;;
    *) exit 2 ;;
esac
