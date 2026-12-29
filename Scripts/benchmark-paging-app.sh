#!/bin/bash
# Alternate the runtime flag with the same installed simulator binary.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${SIMULATOR_ID:-booted}
bundle=com.example.Nuvex
lib=$(xcrun simctl get_app_container "$device" "$bundle" app)/Nuvex.debug.dylib
out=$(mktemp -d .build/paging-runtime.XXXXXXXX)
echo "本次对照 $out"
digest() { shasum -a 256 "$lib" | awk '{print $1}'; }
digest > "$out/installed.txt"
unset SIMCTL_CHILD_QWEN_BENCH_CHAT SIMCTL_CHILD_QWEN_NO_POOL SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER
export SIMCTL_CHILD_QWEN_MTP_FULL_VOCAB=0 SIMCTL_CHILD_QWEN_BENCH_MTP=1
restore() { xcrun simctl launch --terminate-running-process "$device" "$bundle"; }
trap restore EXIT
trial() {
    local mode=$1 task=$2 turn=$3 suite='' suffix='' label="$1-$2-$3"
    if [[ "$task" == code ]]; then suite=code; suffix=-code; fi
    echo "$label" | tee -a "$out/order.txt"
    digest | cmp - "$out/installed.txt"
    SIMCTL_CHILD_QWEN_PAGING="$mode" SIMCTL_CHILD_QWEN_BENCH_SUITE="$suite" \
        Scripts/benchmark-simulator.sh qwen4 repack 8 256
    cp ".build/sim-qwen4-repack-8-max256${suffix}-mtp.json" "$out/$label.json"
    python3 -B Tests/VerifyPaging.py --mode "$mode" "$out/$label.json" >/dev/null
    python3 -B Tests/CompareAnswers.py --tokens "Docs/Measurements/mapped-app/app-mtp-$task-plain-1.json" "$out/$label.json"
}
trial off code warm
trial off writing warm
trial down code 1
trial off code 1
trial off writing 1
trial down writing 1
trial down writing 2
trial off writing 2
trial off code 2
trial down code 2
digest | cmp - "$out/installed.txt"
python3 -B Tests/ReportRuntimePaging.py "$out"
