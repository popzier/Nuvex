#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
sim="${1:-booted}"
bundle=com.example.Nuvex
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug -derivedDataPath .build/DD -destination 'generic/platform=iOS Simulator' build
xcrun simctl install "$sim" .build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app
cache="$(xcrun simctl get_app_container "$sim" "$bundle" data)/Library/Caches"
mkdir -p "$cache"
for file in mac-result mac-ticket; do
    if [[ -f "$cache/$file" ]]; then unlink "$cache/$file"; fi
done
MAC_TEST_SIM_CACHE="$cache" Scripts/test-mac-host.sh &
pid=$!
for i in {1..90}; do
    if [[ -s "$cache/mac-ticket" ]]; then
        SIMCTL_CHILD_STUDIO_CHECK_MAC=1 xcrun simctl launch --terminate-running-process "$sim" "$bundle"
        break
    fi
    kill -0 "$pid" || break
    sleep 1
done
wait "$pid"
