#!/bin/bash
# Install a development-signed build, optionally with the already-downloaded GGUF files.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 || $# -gt 2 || "$1" == "--help" ]]; then
    echo '示例  DEVELOPMENT_TEAM=你的团队ID Scripts/install.sh "iPhone 16 pro" qwen4'
    echo '第二个参数可选 qwen4、qwen3508 或 qwen352。省略时只安装 App。'
    exit 0
fi
device="$1"
bundle="${BUNDLE_ID:-com.example.Nuvex}"
files=()
if [[ $# == 2 ]]; then
    case "$2" in qwen4|qwen3508|qwen352) ;; *) echo '仅支持 qwen4、qwen3508 或 qwen352'; exit 2;; esac
    # Check file content before starting a device transfer.
    names=$(python3 - "$2" <<'PY'
import hashlib, json, pathlib, sys
catalog = json.loads(pathlib.Path("Core/Resources/Weights.json").read_text())
for item in reversed(next(m["files"] for m in catalog if m["id"] == sys.argv[1])):
    path = pathlib.Path("Models") / item["name"]
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        sys.exit("请先下载完整权重，缺少或大小不符 " + str(path))
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4194304), b""):
            digest.update(data)
    if digest.hexdigest() != item["sha256"]:
        sys.exit("模型校验失败 " + str(path))
    print(path)
PY
    )
    while IFS= read -r name; do files+=("$name"); done <<< "$names"
fi
settings=("PRODUCT_BUNDLE_IDENTIFIER=$bundle")
if [[ -n "${DEVELOPMENT_TEAM:-}" ]]; then settings+=("DEVELOPMENT_TEAM=$DEVELOPMENT_TEAM"); fi
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Release \
    -destination 'generic/platform=iOS' -derivedDataPath .build/device -allowProvisioningUpdates \
    "${settings[@]}" build
app=".build/device/Build/Products/Release-iphoneos/Nuvex.app"
codesign --verify --deep --strict "$app"
xcrun devicectl device install app --device "$device" "$app"
if [[ ${#files[@]} -gt 0 ]]; then
    for src in "${files[@]}"; do
        xcrun devicectl device copy to --device "$device" --domain-type appDataContainer \
            --domain-identifier "$bundle" --source "$src" --destination "Documents/${src##*/}"
    done
fi
xcrun devicectl device process launch --device "$device" "$bundle"
