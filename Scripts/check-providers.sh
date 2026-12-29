#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
device=${SIMULATOR_ID:-booted}
bundle=com.example.Nuvex
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug -derivedDataPath .build/DD -destination 'generic/platform=iOS Simulator' build
xcrun simctl install "$device" .build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app
report="$(xcrun simctl get_app_container "$device" "$bundle" data)/Library/Caches/provider-check.txt"
rm -f "$report"
SIMCTL_CHILD_STUDIO_CHECK_PROVIDERS=1 xcrun simctl launch --terminate-running-process "$device" "$bundle"
for i in {1..90}; do
    if [[ -f "$report" ]]; then
        cat "$report"
        grep -q '^PASS' "$report"
        exit
    fi
    sleep 1
done
exit 1
