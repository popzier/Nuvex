#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build/native-authoring
python3 Scripts/generate-native-sdk.py --check
swiftc -O -swift-version 5 Core/Apple/{NativeScript,NativeSDKSource,CodingWorkspace}.swift \
  Tests/NativeAuthoringTests.swift -framework JavaScriptCore -o .build/native-authoring/tests
NUVEX_TEST_TEMP="$PWD/.build/native-authoring" .build/native-authoring/tests
