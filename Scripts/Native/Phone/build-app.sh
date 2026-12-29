#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${DEVELOPMENT_TEAM:?Set DEVELOPMENT_TEAM to your Apple development team}"
if [[ ${INSTALL_APP:-1} == 1 ]]; then
    : "${DEVICE_ID:?Set DEVICE_ID to the target iPhone name or identifier}"
fi
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug -destination 'generic/platform=iOS' -derivedDataPath .build/phone-mtp/app "DEVELOPMENT_TEAM=${DEVELOPMENT_TEAM}" SWIFT_OBJC_BRIDGING_HEADER="$PWD"/Tests/WorkerStop.h 'SWIFT_ACTIVE_COMPILATION_CONDITIONS=DEBUG QWEN_IOS_FAST QWEN_DEPTH QWEN_LIFT QWEN_WORKER_STOP QWEN_COALESCED_PREVIEWS QWEN_DEPTH_REGRESSION QWEN_PAGING' 'OTHER_SWIFT_FLAGS=$(inherited) -Xcc -DQWEN_IOS_FAST' "OTHER_LDFLAGS=$PWD/.build/phone-mtp/libllama.a \$(inherited)" build
codesign --verify --deep --strict .build/phone-mtp/app/Build/Products/Debug-iphoneos/Nuvex.app
if [[ ${INSTALL_APP:-1} == 1 ]]; then
xcrun devicectl device install app --device "$DEVICE_ID" .build/phone-mtp/app/Build/Products/Debug-iphoneos/Nuvex.app --timeout 60

fi
