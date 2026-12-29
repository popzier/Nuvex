#!/bin/bash
# Keep the CLI output location while using the shared Xcode scheme.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/.build/mac-host"
app="$root/Nuvex Mac.app"
settings=("CONFIGURATION_BUILD_DIR=$root")
if [[ -n "${BUNDLE_ID:-}" ]]; then settings+=("PRODUCT_BUNDLE_IDENTIFIER=$BUNDLE_ID"); fi
xcodebuild -quiet -project Apps/macOS/NuvexMac.xcodeproj -scheme NuvexMac \
    -configuration "${BUILD_CONFIGURATION:-Release}" \
    -destination "platform=macOS,arch=$(uname -m)" \
    -derivedDataPath "${DERIVED_DATA_PATH:-.build/mac-host/DD}" \
    "${settings[@]}" build
codesign --verify --deep --strict "$app"
echo "$app"
