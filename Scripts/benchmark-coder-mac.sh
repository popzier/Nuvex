#!/bin/bash
# Run only on the Mac, using the App's shared inference code and prompt suite.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "用法: $0 模型.gguf 输出目录 [轮数，默认3]" >&2
    exit 2
fi
framework="$PWD/.build/binary/llama.xcframework/macos-arm64_x86_64"
if [[ ! -f "$framework/llama.framework/llama" ]]; then
    echo "缺少本地 macOS llama.framework，请先运行 Scripts/smoke.sh 准备。" >&2
    exit 1
fi
mkdir -p .build/qwen35
xcrun --sdk macosx swiftc -O -swift-version 5 -target "$(uname -m)-apple-macosx14.0" \
    -F "$framework" -framework llama -Xlinker -rpath -Xlinker "$framework" \
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Core/Apple/{ModelFiles,ModelDownload,GGUFInspector}.swift \
    Tests/CoderMac.swift -o .build/qwen35/coder-mac
.build/qwen35/coder-mac "$1" "$2" "${3:-3}"
