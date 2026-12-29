#!/bin/bash
# Native adapter contract checks; downloads the pinned macOS framework if absent, but never loads a model.
set -euo pipefail
cd "$(dirname "$0")/.."
bash Scripts/smoke.sh --prepare-only
framework="$PWD/.build/binary/llama.xcframework/macos-arm64_x86_64"
mkdir -p .build/backend-tests
xcrun --sdk macosx swiftc -swift-version 5 -target "$(uname -m)-apple-macosx15.0" \
    -F "$framework" -framework llama -Xlinker -rpath -Xlinker "$framework" \
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift \
    Tests/BackendCompatibility.swift -o .build/backend-tests/tests
.build/backend-tests/tests
