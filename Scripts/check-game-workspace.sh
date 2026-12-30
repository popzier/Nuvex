#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build/mac-host .build/sdk-document
swiftc -module-cache-path .build/sdk-document/ModuleCache Core/Apple/CodingWorkspace.swift \
  Tests/GameWorkspaceTests.swift -o .build/game-workspace-tests
.build/game-workspace-tests
swiftc -module-cache-path .build/sdk-document/ModuleCache Core/Apple/AuthoringContext.swift \
  Tests/AuthoringContextTests.swift -o .build/authoring-context-tests
.build/authoring-context-tests
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
  -derivedDataPath .build/DD -destination 'generic/platform=iOS Simulator' build
sim="${SIMULATOR_ID:-booted}"
xcrun simctl install "$sim" .build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app
data="$(xcrun simctl get_app_container "$sim" com.example.Nuvex data)"
report="$data/Library/Caches/game-check.txt"
if [[ -f "$report" ]]; then mv "$report" ".build/mac-host/previous-game-check-$$.txt"; fi
SIMCTL_CHILD_STUDIO_CHECK_GAME=1 xcrun simctl launch --terminate-running-process "$sim" com.example.Nuvex
for i in {1..60}; do
  if [[ -s "$report" ]]; then cat "$report"; grep -q '^PASS' "$report"; exit; fi
  sleep 1
done
exit 1
