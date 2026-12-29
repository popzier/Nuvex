#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
bash Scripts/check-unit.sh "$@"
if [[ -f .build/llama.cpp-b13721/ggml/src/ggml-common.h ]]; then
    Scripts/check-native.sh
fi
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Release \
  -derivedDataPath .build/DD -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
  -derivedDataPath .build/DD -destination 'generic/platform=iOS Simulator' build
if [[ -f Models/qwen2.5-0.5b-instruct-q4_k_m.gguf ]]; then
    QWEN_EXTENDED=1 Scripts/smoke.sh Models/qwen2.5-0.5b-instruct-q4_k_m.gguf
fi
