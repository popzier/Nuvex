#!/bin/bash
# Build and verify the exact Universal ZIP that will be published.
set -euo pipefail
cd "$(dirname "$0")/.."
version=${1:?Expected a numeric version, e.g. 1.2}
build=${2:?Expected a positive build number}
[[ "$version" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ && "$build" =~ ^[1-9][0-9]*$ ]] || {
    echo "Invalid version or build number." >&2; exit 2
}
owner=${GITHUB_REPOSITORY_OWNER:-example}
[[ "$owner" =~ ^[a-zA-Z0-9-]+$ ]] || exit 2
bundle="io.github.$owner.NuvexMac"
output="$PWD/.build/mac-release/v$version-$build"
mkdir -p "$PWD/.build/mac-release"
work=$(mktemp -d "$PWD/.build/mac-release/work.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cp Apps/macOS/Info.plist "$work/Info.plist"
plutil -replace CFBundleShortVersionString -string "$version" "$work/Info.plist"
plutil -replace CFBundleVersion -string "$build" "$work/Info.plist"

xcodebuild -quiet -project Apps/macOS/NuvexMac.xcodeproj -scheme NuvexMac \
    -configuration Release -destination 'generic/platform=macOS' \
    -derivedDataPath "$work/DD" -archivePath "$work/NuvexMac.xcarchive" \
    'ARCHS=arm64 x86_64' ONLY_ACTIVE_ARCH=NO PRODUCT_BUNDLE_IDENTIFIER="$bundle" \
    INFOPLIST_FILE="$work/Info.plist" STRIP_INSTALLED_PRODUCT=YES STRIP_STYLE=non-global DEBUG_INFORMATION_FORMAT=dwarf \
    "OTHER_SWIFT_FLAGS=\$(inherited) -file-prefix-map $PWD=/src/Nuvex -debug-prefix-map $PWD=/src/Nuvex" archive

archive="$work/NuvexMac.xcarchive/Products/Applications/Nuvex Mac.app"
zip="Nuvex-Mac-$version-universal.zip"
codesign --verify --deep --strict "$archive"
ditto -c -k --keepParent --norsrc --noextattr "$archive" "$work/$zip"
ditto -xk "$work/$zip" "$work/extracted"
app="$work/extracted/Nuvex Mac.app"
codesign --verify --deep --strict "$app"
python3 Scripts/check-model-licenses.py --macos "$app"
for bin in "$app/Contents/MacOS/NuvexMac" "$app/Contents/Frameworks/llama.framework/llama"; do
    case "$(lipo -archs "$bin")" in
        "arm64 x86_64"|"x86_64 arm64") ;;
        *) echo 'Missing Universal architecture.' >&2; exit 1 ;;
    esac
done
python3 - "$work/$zip" "$version" "$build" "$bundle" <<'PY'
import pathlib, plistlib, sys, zipfile
path, version, build, bundle = sys.argv[1:]
prefix = "Nuvex Mac.app/Contents/"
with zipfile.ZipFile(path) as package:
    info = plistlib.loads(package.read(prefix + "Info.plist"))
    if (info["CFBundleShortVersionString"], info["CFBundleVersion"], info["CFBundleIdentifier"]) != (version, build, bundle):
        sys.exit("Unexpected app version or identity")
    for resource in ("BrandIcon.png", "AppIcon.icns", "Nuvex-LICENSE.txt", "llama-LICENSE.txt"):
        if not package.read(prefix + "Resources/" + resource):
            sys.exit("Missing required resource")
    home = str(pathlib.Path.home()).encode()
    for item in package.namelist():
        data = package.read(item)
        if item == prefix + "Frameworks/llama.framework/Versions/A/llama":
            # The checksum-pinned upstream binary embeds its own GitHub runner source paths.
            data = data.replace(b"/Users/runner/work/llama.cpp/llama.cpp/", b"")

        if not item.startswith("Nuvex Mac.app/") or item.lower().endswith(
            (".ds_store", ".p12", ".p8", ".pem", ".key", ".gguf", ".mobileprovision", ".log")
        ) or home in data or b"/Users/" in data:
            sys.exit("Unexpected file or local path in release")
PY
mkdir -p "$output"
mv "$work/$zip" "$output/$zip"
cd "$output"
shasum -a 256 "$zip" > SHA256SUMS.txt
shasum -a 256 -c SHA256SUMS.txt
