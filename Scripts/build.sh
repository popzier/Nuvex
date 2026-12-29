#!/bin/bash
# iOS builds skip signing, macOS uses local ad hoc signing. Use install.sh or Xcode for device installation.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 ]]; then echo 'Too many arguments.' >&2; exit 2; fi
case "${1:-simulator}" in
    simulator) destination='generic/platform=iOS Simulator' ;;
    device) destination='generic/platform=iOS' ;;
    macos) exec bash Scripts/build-mac-host.sh ;;
    windows|android) echo 'This platform has an integration boundary only; see Apps/Windows or Apps/Android.' >&2; exit 2 ;;
    --help|-h)
        echo 'Usage: bash Scripts/build.sh [simulator|device|macos]'
        echo 'Optional: BUILD_CONFIGURATION, DERIVED_DATA_PATH, BUNDLE_ID'
        exit 0 ;;
    *) echo 'Expected simulator, device or macos; use --help for usage.' >&2; exit 2 ;;
esac
settings=(CODE_SIGNING_ALLOWED=NO)
if [[ -n "${BUNDLE_ID:-}" ]]; then settings+=("PRODUCT_BUNDLE_IDENTIFIER=$BUNDLE_ID"); fi
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex \
    -configuration "${BUILD_CONFIGURATION:-Debug}" \
    -destination "$destination" -derivedDataPath "${DERIVED_DATA_PATH:-.build/DD}" \
    "${settings[@]}" build
