#!/bin/bash
# Real-weight Engine regression on an already booted arm64 iOS simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 0 ]]; then
    echo '用法  SIMULATOR_ID=booted Scripts/check-app-mtp.sh' >&2
    exit 2
fi
mkdir -p .build
model=$(python3 -B Scripts/verified-qwen4.py)
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -target arm64-apple-ios17.0-simulator \
    -I Vendor/include -L Vendor/iphonesimulator Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/AppMTP.swift \
    -lllama -o .build/test-app-mtp
unset SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER SIMCTL_CHILD_QWEN_NO_POOL
log=.build/test-app-mtp.log
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/test-app-mtp" "$model" 2>"$log" || {
    tail -30 "$log" >&2
    exit 1
}
