#!/bin/bash
# Assemble a paging runner from the exact CPU and graph objects used by
# check-selection. No installed apps, model files or static libraries change.
set -euo pipefail
cd "$(dirname "$0")/.."
sel=${1:-}
if [[ $# != 1 || "$sel" != .build/selection-check.* || ! -s "$sel/sources" ||
      ! -s "$sel/model.o" || ! -s "$sel/graph.o" || ! -x "$sel/depth" ]]; then
    echo '用法  Scripts/check-paging.sh <check-selection 目录>' >&2
    exit 2
fi
team=$(sed -n 1p "$sel/sources")
fold=$(sed -n 2p "$sel/sources")
if [[ "$team" != .build/depth-check.* || "$fold" != .build/fold-check.* ||
      ! -s "$fold/packed.o" || $(cat "$team/team-mode") != all ]] ||
      ! cmp -s "$fold/repack.o" "$team/repack.o"; then
    echo '原构建的线程对象与重排对象不匹配。' >&2
    exit 2
fi
out=$(mktemp -d .build/paging-check.XXXXXXXX)
echo "本次构建 $out"
device=${SIMULATOR_ID:-booted}
cpu=(xcrun --sdk macosx clang -std=c11 -arch arm64 -Wall -Wextra -Wpedantic -Werror
     -I Scripts/Native/Paging Tests/Rank.c)
"${cpu[@]}" -O3 -o "$out/rank"
"${cpu[@]}" -O3 -DQWEN_RANK_SCALAR -o "$out/scalar"
"${cpu[@]}" -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -o "$out/sanitize"
"$out/rank" --bench
"$out/scalar" --bench
"$out/sanitize"
ggml=.build/llama.cpp-b13721/ggml
xcrun --sdk macosx clang -std=gnu11 -O2 -Wall -Wextra -Wno-unused-function \
    -I "$ggml/include" -I "$ggml/src" -I Tests -I Scripts/Native/Paging \
    Tests/AutoWindow.c -framework Accelerate -o "$out/auto-window"
"$out/auto-window"
xcrun --sdk iphonesimulator clang -std=gnu11 -arch arm64 -O2 -mios-simulator-version-min=17.0 \
    -Wall -Wextra -Werror Tests/MappingPages.c -o "$out/pages"
xcrun simctl spawn "$device" "$PWD/$out/pages" "$PWD/$out" > "$out/pages.csv"
python3 -B Tests/VerifyMapping.py "$out/pages.csv"

printf '#include "Depth.h"\n#include "Paging.h"\n' > "$out/Interface.h"
python3 -B Scripts/Native/Paging/prepare.py "$team" "$fold" "$out"
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_PAGING -target arm64-apple-ios17.0-simulator \
    -I Vendor/include -I Tests -L Vendor/iphonesimulator -import-objc-header "$out/Interface.h" \
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift "$out/cpu.o" "$fold/packed.o" "$fold/repack.o" "$sel/model.o" "$sel/graph.o" \
    -lllama -o "$out/depth"
printf '%s\n' "$team" "$fold" "$sel" > "$out/sources"
