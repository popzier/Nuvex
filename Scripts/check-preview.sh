#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
out=$(mktemp -d .build/preview-check.XXXXXXXX)
xcrun --sdk iphonesimulator swiftc -O -swift-version 6 -D QWEN_COALESCED_PREVIEWS \
    -target arm64-apple-ios17.0-simulator Apps/iOS/ReplyPreview.swift Tests/Preview.swift -o "$out/check"
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/check"
