#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash Scripts/smoke.sh --prepare-only
framework="$PWD/.build/binary/llama.xcframework/macos-arm64_x86_64"
mkdir -p .build/mac-host
sources=()
source_list=$(python3 Scripts/source-files.py macos-tests)
while IFS= read -r source; do sources+=("$source"); done <<< "$source_list"
xcrun --sdk macosx swiftc -swift-version 5 -target "$(uname -m)-apple-macosx15.0" \
    -F "$framework" -framework llama -Xlinker -rpath -Xlinker "$framework" \
    "${sources[@]}" Tests/MacHostSmoke.swift -o .build/mac-host/MacHostSmoke
.build/mac-host/MacHostSmoke --models "${1:-$PWD/Models}"
