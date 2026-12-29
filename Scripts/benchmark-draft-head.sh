#!/bin/bash
# One installed simulator Debug app. Alternate full and adaptive MTP heads.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${SIMULATOR_ID:-booted}
if [[ "${SIM_I8MM:-1}" != 1 || "$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)" != 1 ]]; then
    echo '此对照测试需要支持 I8MM 的 Mac 和启用了 I8MM 的模拟器构建。' >&2
    exit 1
fi
mkdir -p .build
out=$(mktemp -d .build/draft-head.XXXXXXXX)
echo "本轮数据 $out"
unset SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER SIMCTL_CHILD_QWEN_NO_POOL SIMCTL_CHILD_QWEN_BENCH_CHAT
unset SIMCTL_CHILD_QWEN_BENCH_MTP SIMCTL_CHILD_QWEN_BENCH_SUITE SIMCTL_CHILD_QWEN_MTP_BANDS
unset SIMCTL_CHILD_QWEN_MTP_FULL_VOCAB
model=$(python3 -B Scripts/verified-qwen4.py)
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -target arm64-apple-ios17.0-simulator \
    -I Vendor/include -L Vendor/iphonesimulator Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift \
    -lllama -o "$out/engine"
# Exercise languages outside the workloads used to choose a band count.
languages() {
    local name=$1 mode=$2 bands=$3
    SIMCTL_CHILD_QWEN_BENCH_SUITE=languages SIMCTL_CHILD_QWEN_MTP_BANDS="$bands" \
        xcrun simctl spawn "$device" "$PWD/$out/engine" "$model" 128 "$mode" \
        >"$out/lang-$name.json" 2>"$out/lang-$name.log" || { tail -12 "$out/lang-$name.log"; exit 1; }
    if [[ $mode == mtp ]]; then
        python3 -B Tests/CompareMTP.py "$out/lang-base.json" "$out/lang-$name.json"
    fi
}
languages base baseline 0
languages full mtp 0
languages bands mtp 24
app() {
    local suite=$1 kind=$2 round=$3 full=0 suffix="" tag=""
    if [[ $suite == code ]]; then suffix=-code; tag=code; fi
    if [[ $kind == full ]]; then full=1; fi
    echo "运行 $suite $kind $round"
    SIMCTL_CHILD_QWEN_BENCH_SUITE="$tag" SIMCTL_CHILD_QWEN_BENCH_MTP=1 SIMCTL_CHILD_QWEN_MTP_FULL_VOCAB="$full" \
        Scripts/benchmark-simulator.sh qwen4 repack 8 256
    local f="$out/$suite-$kind-$round.json"
    cp ".build/sim-qwen4-repack-8-max256$suffix-mtp.json" "$f"
    python3 -B Tests/CompareAnswers.py --tokens "Docs/Measurements/rows-app/app-mtp-$suite-plain-1.json" "$f"
    python3 -B Tests/VerifyDraftHead.py --trial "$f"
}
restore() {
    xcrun simctl launch --terminate-running-process "$device" "${BUNDLE_ID:-com.example.Nuvex}"
}
trap restore EXIT
SIMCTL_CHILD_QWEN_BENCH_CHAT=1 Scripts/benchmark-simulator.sh qwen4 repack 8 64
cp .build/sim-qwen4-repack-8-max64-chat.json "$out/app-mtp-warm.json"
python3 -B Tests/CompareAnswers.py --tokens Docs/Measurements/sim-state-app-new-chat.json "$out/app-mtp-warm.json"
pair() {
    local first=$1 second=$(( $1 + 1 ))
    app code full "$first"
    app code bands "$first"
    app writing full "$first"
    app writing bands "$first"
    app writing bands "$second"
    app writing full "$second"
    app code bands "$second"
    app code full "$second"
}
pair 1
languages bands-2 mtp 24
languages full-2 mtp 0
languages full-3 mtp 0
languages bands-3 mtp 24
languages bands-4 mtp 24
languages full-4 mtp 0
pair 3
python3 -B Tests/VerifyDraftHead.py "$out"
