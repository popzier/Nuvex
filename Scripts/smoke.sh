#!/bin/bash
# Exercise the app's Swift inference path on macOS, using the matching upstream binary.
set -euo pipefail
if [[ ${1:-} != --prepare-only ]] && [[ $# -lt 1 || $# -gt 2 || ! -f "$1" ]]; then
    echo "用法: $0 模型或首片.gguf [\"问题\"]" >&2
    exit 2
fi
root="$(cd "$(dirname "$0")/.." && pwd)"
build="$root/.build"
archive="$build/llama.zip"
tag=b13721
digest=3028175c92adbabddf5838077d7ae15b2b970dbab0a6e6fc2aead3c74c92a4cf
slice=macos-arm64_x86_64
framework="$build/binary/llama.xcframework/$slice"
if [[ ! -f "$framework/llama.framework/llama" ]]; then
    mkdir -p "$build/binary/llama.xcframework"
    stage="$(mktemp -d "$build/llama-smoke.XXXXXXXX")"
    trap 'rm -rf "$stage"' EXIT
    candidate="$archive"
    if [[ ! -f "$candidate" ]]; then
        candidate="$stage/llama.zip"
        curl --fail --location --retry 3 \
            "https://github.com/ggml-org/llama.cpp/releases/download/$tag/llama-$tag-xcframework.zip" \
            -o "$candidate"
    fi
    echo "$digest  $candidate" | shasum -a 256 -c - >&2
    if [[ "$candidate" != "$archive" ]]; then mv "$candidate" "$archive"; fi
    unzip -q "$archive" "build-apple/llama.xcframework/$slice/llama.framework/*" -d "$stage"
    ditto "$stage/build-apple/llama.xcframework/$slice" "$framework"
fi

if [[ $1 == --prepare-only ]]; then exit 0; fi
xcrun --sdk macosx swiftc -O -swift-version 5 -target "$(uname -m)-apple-macosx14.0" \
    -F "$framework" -framework llama -Xlinker -rpath -Xlinker "$framework" \
    "$root"/Core/Inference/Sources/NuvexInference/*.swift "$root"/Backends/LlamaCpp/Apple/*.swift "$root"/Core/Apple/{ModelFiles,ModelDownload,GGUFInspector}.swift \
    "$root/Tests/EngineSmoke.swift" -o "$build/engine-smoke"
"$build/engine-smoke" "$@"
