#!/bin/bash
# Evaluate the installed Debug app. No downloads, installs, or physical devices.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 0 ]]; then
    echo '用法  SIMULATOR_ID=booted Scripts/benchmark-app-mtp.sh' >&2
    exit 2
fi
device=${SIMULATOR_ID:-booted}
mkdir -p .build
out=$(mktemp -d .build/app-mtp.XXXXXXXX)
echo "本轮数据 $out"
unset SIMCTL_CHILD_QWEN_BENCH_SUITE SIMCTL_CHILD_QWEN_BENCH_CHAT SIMCTL_CHILD_QWEN_BENCH_MTP
unset SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER SIMCTL_CHILD_QWEN_NO_POOL
restore() {
    xcrun simctl launch --terminate-running-process "$device" "${BUNDLE_ID:-com.example.Nuvex}"
}
trap restore EXIT
bench() {
    local suite=$1 mode=$2 id=$3 suffix="" tag= flag=0
    if [[ "$suite" == code ]]; then suffix=-code; tag=code; fi
    if [[ "$mode" == mtp ]]; then suffix="$suffix-mtp"; flag=1; fi
    local record="$out/app-mtp-$suite-$mode-$id.json"
    echo "运行 $suite $mode $id"
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$tag" SIMCTL_CHILD_QWEN_BENCH_MTP="$flag" \
        Scripts/benchmark-simulator.sh qwen4 repack 8 256
    cp ".build/sim-qwen4-repack-8-max256$suffix.json" "$record"
    python3 -B Tests/CompareAnswers.py --tokens "$out/app-mtp-$suite-plain-1.json" "$record"
}
# Exercise the normal sampler before timing. Do not include it in greedy rates.
SIMCTL_CHILD_QWEN_BENCH_CHAT=1 Scripts/benchmark-simulator.sh qwen4 repack 8 64
cp .build/sim-qwen4-repack-8-max64-chat.json "$out/app-mtp-warm.json"
python3 -B Tests/CompareAnswers.py --tokens Docs/Measurements/sim-state-app-new-chat.json "$out/app-mtp-warm.json"
bench code plain 1
bench code mtp 1
bench writing plain 1
bench writing mtp 1
bench writing mtp 2
bench writing plain 2
bench code mtp 2
bench code plain 2
# First long prompts can still touch uncached pages of the two files.
# Compare only runs 2 and 3, which reverse the order of the two modes.
bench code plain 3
bench code mtp 3
bench writing plain 3
bench writing mtp 3
python3 -B Tests/VerifyAppMTP.py "$out"
