#!/bin/bash
# Build and install the opt-in iPhone MTP variant with the original model files.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 1 ]]; then echo '用法  Scripts/build-phone-mtp.sh <check-linear 目录>'; exit 2; fi
python3 -B Scripts/Native/Phone/prepare.py "$1"
bash Scripts/Native/Phone/build-native.sh
cp .build/phone-mtp/libllama.a Vendor/iphoneos/libllama.a
bash Scripts/Native/Phone/build-app.sh
