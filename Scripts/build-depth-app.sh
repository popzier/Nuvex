#!/bin/bash
# Optional simulator-only Debug build. Keep the normal App and archive intact.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-}
if [[ $# -ne 1 || "$out" != .build/depth-check.* || ! -x "$out/depth" ]]; then
    echo '用法  Scripts/build-depth-app.sh 通过检查的构建目录' >&2
    exit 2
fi
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
    -derivedDataPath "$out/DD" -destination 'generic/platform=iOS Simulator' \
    ARCHS=arm64 SWIFT_OBJC_BRIDGING_HEADER="$PWD"/Tests/Depth.h 'SWIFT_ACTIVE_COMPILATION_CONDITIONS=DEBUG QWEN_DEPTH' \
    "OTHER_LDFLAGS=\"$PWD/$out/cpu.o\" \"$PWD/$out/repack.o\" \$(inherited)" build
echo "模拟器 App  $out/DD/Build/Products/Debug-iphonesimulator/Nuvex.app"
