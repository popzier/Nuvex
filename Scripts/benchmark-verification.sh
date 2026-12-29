#!/bin/bash
# Compare two local arm64 simulator archives on the same complete model.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=mtp
check=--target
if [[ "${1:-}" == --depth ]]; then
    shift
    if [[ $# != 2 || ! -x "$1/depth" || ! -x "$2/depth" ]]; then
        echo '多候选对照需要两个由 Scripts/check-depth.sh 生成的目录。' >&2
        exit 2
    fi
    mode=dynamic
    check=--target-depth
    set -- "$1/depth" "$2/depth"
fi
if [[ $# != 2 || ! -s "$1" || ! -s "$2" ]] || cmp -s "$1" "$2"; then
    echo '请依次提供不同的旧版和新版静态库路径，或使用 --depth 和两个不同的多候选构建目录。' >&2
    exit 2
fi
mkdir -p .build
out=$(mktemp -d .build/verify-engine.XXXXXXXX)
echo "本轮数据 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
compiler=(xcrun --sdk iphonesimulator swiftc -O -D DEBUG -target arm64-apple-ios17.0-simulator
    -I Vendor/include Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift)
if [[ "$mode" == dynamic ]]; then
    cp "$1" "$out/base"
    cp "$2" "$out/all"
else
    "${compiler[@]}" "$1" -o "$out/base"
    "${compiler[@]}" "$2" -o "$out/all"
fi
trial() {
    local engine=$1 suite=$2 trial=$3 limit=$4
    local file="$out/$engine-$suite-$trial"
    local control="Docs/Measurements/sim-dflash-$limit-baseline.json"
    if [[ "$suite" == code ]]; then control=Docs/Measurements/sim-state-code-baseline.json; fi
    SIMCTL_CHILD_QWEN_MTP_BANDS=24 SIMCTL_CHILD_QWEN_BENCH_SUITE="$suite" \
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/$engine" "$model" "$limit" "$mode" \
        >"$file.json" 2>"$file.log" || { tail -10 "$file.log"; exit 1; }
    python3 -B Tests/CompareMTP.py "$control" "$file.json"
}
trial all chat warm 64
trial base chat warm 64
for suite in code chat; do
    trial base "$suite" 1 256
    trial all "$suite" 1 256
    trial all "$suite" 2 256
    trial base "$suite" 2 256
done
python3 -B Tests/VerifyRowKernels.py "$check" "$out"
