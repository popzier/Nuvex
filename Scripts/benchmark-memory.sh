#!/bin/bash
# Simulator only. Observe a deliberate release between two complete requests.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
model=$(python3 Scripts/verified-qwen4.py)
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -target arm64-apple-ios17.0-simulator \
    -I Vendor/include -L Vendor/iphonesimulator Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/MemorySnapshot.swift Tests/MemoryRelease.swift \
    -lllama -o .build/sim-memory
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/sim-memory" "$model" \
    >.build/sim-memory.json 2>.build/sim-memory.log || { tail -25 .build/sim-memory.log >&2; exit 1; }
cat .build/sim-memory.json
