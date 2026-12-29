#!/bin/bash
# Rebuild the offline prompt IDs using the same template and vocabulary as the App.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d .build/probe-vocab.XXXXXXXX)
echo "本次记录 $out"
xcrun --sdk iphonesimulator swiftc -O -target arm64-apple-ios17.0-simulator     -I Vendor/include -L Vendor/iphonesimulator Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/ProbePrompts.swift     -lllama -o "$out/prompts"
logs=$PWD/Docs/Measurements/linear-engine/probes
model=$(python3 -B Scripts/verified-qwen4.py)
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/prompts" "$model" "$logs/code.json" "$logs/chat.json"     >"$out/prompts.json" 2>"$out/load.log" || { tail -10 "$out/load.log"; exit 1; }
python3 -B - "$out/prompts.json" <<'PY'
import json,sys
saved = json.load(open('Docs/Measurements/gate-engine/history/prompts.json'))
if json.load(open(sys.argv[1])) != saved:
    raise SystemExit("提示词 ID 不一致")
print('全部提示词 ID 与 App 模板一致')
PY
