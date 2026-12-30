#!/bin/bash
# Tests that do not require a model, device, signing identity or API credentials.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build/unit
python3 Scripts/generate-native-sdk.py --check
node --test Tests/NativeSDKRuntime.test.mjs
swift test --package-path Core/Inference --scratch-path .build/unit/inference
python3 -B Tests/TestArchitecture.py
python3 -B Tests/TestPublicRelease.py
python3 -B Tests/TestModelLicenses.py
python3 -B Tests/TestReleaseSanitizer.py
python3 -B Tests/TestCompareMTP.py
python3 -B Tests/TestLookahead.py
swiftc Core/Apple/MarkdownDocument.swift Tests/MarkdownTests.swift -o .build/unit/markdown-tests
.build/unit/markdown-tests
swiftc -O Core/Apple/GGUFInspector.swift Tests/GGUFInspectorTests.swift -o .build/unit/gguf-tests
.build/unit/gguf-tests
swiftc -O Core/Apple/ModelDownload.swift Tests/ModelDownloadTests.swift -o .build/unit/download-tests
.build/unit/download-tests "$@"
swiftc Core/Apple/CodingWorkspace.swift Tests/CodingWorkspaceTests.swift \
    -framework JavaScriptCore -o .build/unit/coding-tests
.build/unit/coding-tests
bash Scripts/check-sdk-document.sh
