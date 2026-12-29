#!/bin/bash
# Xcode build phase. Generate macOS icons from the same artwork used in the menu.
set -euo pipefail
resources="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH"
icons="$DERIVED_FILE_DIR/AppIcon.iconset"
mkdir -p "$resources" "$icons"
cp "$SRCROOT/AppIcon.png" "$resources/BrandIcon.png"
cp "$SRCROOT/../../LICENSE" "$resources/Nuvex-LICENSE.txt"
for size in 16 32 128 256 512; do
    for scale in 1 2; do
        suffix=""
        if [[ $scale == 2 ]]; then suffix="@2x"; fi
        sips -Z $((size*scale)) "$SRCROOT/AppIcon.png" --out "$icons/icon_${size}x${size}${suffix}.png" >/dev/null
    done
done
iconutil -c icns "$icons" -o "$resources/AppIcon.icns"
