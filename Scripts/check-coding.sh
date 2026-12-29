#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
swiftc Core/Apple/CodingWorkspace.swift Tests/CodingWorkspaceTests.swift -framework JavaScriptCore -o .build/coding-tests
.build/coding-tests
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
  -derivedDataPath .build/DD -destination 'generic/platform=iOS Simulator' build
xcrun simctl install "${SIMULATOR_ID:-booted}" .build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app
project_data=$(xcrun simctl get_app_container "${SIMULATOR_ID:-booted}" com.example.Nuvex data)
rm -f "$project_data/Library/Caches/CodingSmoke.json"
SIMCTL_CHILD_QWEN_TEST_MODEL=qwen4 SIMCTL_CHILD_QWEN_AGENT_SMOKE=1 \
  xcrun simctl launch --terminate-running-process "${SIMULATOR_ID:-booted}" com.example.Nuvex
python3 - <<'PY'
import json, os, pathlib, subprocess, time
base = pathlib.Path(subprocess.check_output(['xcrun','simctl','get_app_container',os.environ.get('SIMULATOR_ID','booted'),'com.example.Nuvex','data'],text=True).strip())
result = base/'Library/Caches/CodingSmoke.json'
started=time.time()
while time.time()-started < 300:
    if result.exists() and result.stat().st_mtime >= started-5:
        data=json.loads(result.read_text()); print(json.dumps(data,ensure_ascii=False,indent=2))
        assert data['passed'], data
        break
    time.sleep(1)
else: raise SystemExit('Coding smoke timed out; inspect the chat and model files')
PY
