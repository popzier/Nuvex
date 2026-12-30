#!/bin/bash
# Run on an already booted arm64 iOS simulator. Optional mode and prompt.
set -euo pipefail
cd "$(dirname "$0")/.."
device="${SIMULATOR_ID:-booted}"
bundle=com.example.Nuvex
model="${1:-}"
case "$model" in
    qwen4) files=(Models/Qwen4-35B-A3B-IQ1_S-PLE1-0000{2,1}-of-00002.gguf) ;;
    qwen3508) files=(Models/Qwen3.5-0.8B-Q4_K_M.gguf) ;;
    qwen352) files=(Models/Qwen3.5-2B-Q4_K_M.gguf) ;;
    '') files=() ;;
    *) echo '用法  Scripts/simulator.sh [qwen4|qwen3508|qwen352] [问题]'; exit 2 ;;
esac
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
    -derivedDataPath .build/DD -destination 'generic/platform=iOS Simulator' build
xcrun simctl install "$device" .build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app
data=$(xcrun simctl get_app_container "$device" "$bundle" data)
if [[ ${#files[@]} -gt 0 ]]; then
    for source in "${files[@]}"; do
        dest="$data/Documents/${source##*/}"
        if [[ ! -e "$dest" ]]; then
            cp -c "$source" "$dest"
        elif ! cmp -s "$source" "$dest"; then
            echo "模拟器内已有不同的同名文件，未覆盖 $dest"; exit 1
        fi
    done
    export SIMCTL_CHILD_QWEN_TEST_MODEL="$model"
fi
if [[ $# -ge 2 ]]; then export SIMCTL_CHILD_QWEN_SMOKE_PROMPT="$2"; fi
xcrun simctl launch --terminate-running-process "$device" "$bundle"
