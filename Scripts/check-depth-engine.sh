#!/bin/bash
# Real model regression of the Engine linked to the isolated simulator kernels.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-}
if [[ $# -ne 1 || "$out" != .build/depth-check.* || ! -x "$out/depth" ]]; then
    echo '用法  Scripts/check-depth-engine.sh 通过检查的构建目录' >&2
    exit 2
fi
model=$(python3 -B Scripts/verified-qwen4.py)
unset SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER SIMCTL_CHILD_QWEN_NO_POOL SIMCTL_CHILD_QWEN_MTP_FULL_VOCAB
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_DEPTH_REGRESSION -target arm64-apple-ios17.0-simulator \
    -I Vendor/include -L Vendor/iphonesimulator -import-objc-header Tests/Depth.h \
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/AppMTP.swift "$out/cpu.o" "$out/repack.o" -lllama -o "$out/engine"
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/engine" "$model" 2>"$out/engine.log" || {
    tail -15 "$out/engine.log" >&2
    exit 1
}
