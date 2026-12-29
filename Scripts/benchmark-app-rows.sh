#!/bin/bash
# Alternate two Debug builds on one simulator. The second is left installed.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 2 ]]; then
    echo '用法  Scripts/benchmark-app-rows.sh 上版/Nuvex.app 新版/Nuvex.app' >&2
    exit 2
fi
device=${SIMULATOR_ID:-booted}
bundle=com.example.Nuvex
prior=$1
current=$2
lib=Nuvex.debug.dylib
for version in "$prior" "$current"; do
    if [[ ! -s "$version/$lib" || "$(plutil -extract CFBundleIdentifier raw "$version/Info.plist")" != "$bundle" ||
          "$(plutil -extract DTPlatformName raw "$version/Info.plist")" != iphonesimulator ]]; then
        echo "需要Nuvex的模拟器 Debug 构建  $version" >&2
        exit 2
    fi
done
if cmp -s "$prior/$lib" "$current/$lib"; then
    echo '两份构建的推理代码相同，无法比较。' >&2
    exit 2
fi
mkdir -p .build
out=$(mktemp -d .build/rows-ab.XXXXXXXX)
echo "本轮数据 $out"
unset SIMCTL_CHILD_QWEN_NO_POOL SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER SIMCTL_CHILD_QWEN_BENCH_CHAT
# Historical builds only support a full head. New verification experiments
# can require the same measured 24 bands in both builds.
check=--app
case "${QWEN_ROW_DRAFT:-60}" in
    60) export SIMCTL_CHILD_QWEN_MTP_FULL_VOCAB=1 ;;
    24) export SIMCTL_CHILD_QWEN_MTP_FULL_VOCAB=0; check=--app-dynamic
        case "${QWEN_ROW_DEPTH:-0}" in
            0) ;;
            1) check=--app-depth ;;
            both) check=--app-depth-kernels ;;
            lift) check=--app-lift; unset SIMCTL_CHILD_QWEN_LIFT SIMCTL_CHILD_QWEN_PAGING ;;
            *) echo 'QWEN_ROW_DEPTH 仅支持 0、1、both 或 lift。' >&2; exit 2 ;;
        esac ;;
    *) echo 'QWEN_ROW_DRAFT 仅支持 60 和 24。' >&2; exit 2 ;;
esac
restore() {
    xcrun simctl install "$device" "$current"
    xcrun simctl launch --terminate-running-process "$device" "$bundle"
}
trap restore EXIT
run_build() {
    local label=$1 version=$2 number=$3 installed job suffix tag
    shift 3
    xcrun simctl install "$device" "$version"
    installed=$(xcrun simctl get_app_container "$device" "$bundle" app)
    cmp "$version/$lib" "$installed/$lib"
    echo "$label $number $(shasum -a 256 "$installed/$lib" | cut -d' ' -f1)" >> "$out/versions.txt"
    for job in "$@"; do
        echo "$label $number $job"
        suffix=""
        tag=""
        if [[ "$job" == code ]]; then suffix=-code; tag=code; fi
        SIMCTL_CHILD_QWEN_BENCH_SUITE="$tag" SIMCTL_CHILD_QWEN_BENCH_MTP=1 \
            Scripts/benchmark-simulator.sh qwen4 repack 8 256
        cp ".build/sim-qwen4-repack-8-max256${suffix}-mtp.json" "$out/$label-$job-$number.json"
        python3 -B Tests/CompareAnswers.py --tokens "Docs/Measurements/mapped-app/app-mtp-$job-plain-1.json" \
            "$out/$label-$job-$number.json"
    done
}
run_build prior "$prior" 1 code writing
run_build rows "$current" 1 code writing
run_build rows "$current" 2 writing code
run_build prior "$prior" 2 writing code
python3 -B Tests/VerifyRowKernels.py "$check" "$out"
