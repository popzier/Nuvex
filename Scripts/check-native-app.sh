#!/bin/bash
# Uses only the booted simulator. Creates a new sample in the app library.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${SIMULATOR_ID:-booted}
bundle=com.example.Nuvex
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
  -derivedDataPath .build/DD -destination 'generic/platform=iOS Simulator' build
xcrun simctl install "$device" .build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app
data=$(xcrun simctl get_app_container "$device" "$bundle" data)
report="$data/Library/Caches/NativeSmoke.json"
run_check() {
  rm -f "$report"
  SIMCTL_CHILD_QWEN_NATIVE_SMOKE="$1" \
    xcrun simctl launch --terminate-running-process "$device" "$bundle"
  python3 - "$report" "$2" <<'PY'
import json, pathlib, sys, time
path, key = pathlib.Path(sys.argv[1]), sys.argv[2]
for _ in range(300):
    if path.exists():
        r = json.loads(path.read_text())
        assert "error" not in r, r
        if key in r:
            assert json.loads(r[key])["count"] == 2, r
            if key == "rollback":
                assert r["copy"] == "isolated", r
                assert "新的计数器" in r["modified"] and "再加一次" in r["modified"], r
                assert json.loads(r["tap"])["count"] == json.loads(r["afterEdit"])["count"] == 2, r
            print("PASS", key, r)
            break
    time.sleep(1)
else:
    raise SystemExit("Timeout waiting for native smoke test. Check the selected model and simulator.")
PY
}
run_check new rollback
cp "$report" .build/native-smoke.json
id=$(python3 -c 'import json;print(json.load(open(".build/native-smoke.json"))["id"])')
run_check "$id" restored
SIMCTL_CHILD_QWEN_STUDIO_OPEN="$id" xcrun simctl launch --terminate-running-process "$device" "$bundle"
