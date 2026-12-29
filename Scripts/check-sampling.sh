#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3 -std=c++17 \
  -I Vendor/include Tests/Sampling.cpp Scripts/Native/Sampling.cpp Vendor/iphonesimulator/libllama.a \
  -framework Accelerate -framework Foundation -o .build/test-sampling
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/test-sampling"
