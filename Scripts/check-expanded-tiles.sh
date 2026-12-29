#!/bin/bash
# Host-only correctness tests for the simulator's expanded expert tiles.
set -euo pipefail
cd "$(dirname "$0")/.."
ggml=.build/llama.cpp-b13721/ggml/src
reference="$ggml/ggml-cpu/arch/arm/quants.c"
if [[ ! -f "$reference" ]]; then
    echo '缺少 b13721 源码。请先运行 Scripts/build-llama.sh iphonesimulator。' >&2
    exit 1
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/qwen-expanded.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
flags=(-arch arm64 -march=armv8.2-a+dotprod+fp16 -DNDEBUG -O3
       -I "$ggml" -I "$ggml/../include" -I "$ggml/ggml-cpu")
# The macOS target excludes simulator-only patches in the b13721 source.
xcrun --sdk macosx clang "${flags[@]}" -std=gnu11 -c "$reference" -o "$work/reference.o"
tests=(ExpandedIQ1 ExpandedIQ2)
if [[ $# == 2 && "$1" == --fold && -f "$2/IQ2Shared.h" ]]; then
    tests=(ExpandedIQ1 IQ1Rows IQ1Multi IQ2Shared IQ2Multi)
    flags+=(-DQWEN_FOLD -I "$2" -I Scripts/Native/Fold -march=armv8.2-a+dotprod+fp16+i8mm)
elif [[ $# != 0 ]]; then
    echo '用法  Scripts/check-expanded-tiles.sh [--fold 构建目录]' >&2
    exit 2
fi
for test in "${tests[@]}"; do
    xcrun --sdk macosx clang++ "${flags[@]}" -std=c++17 -Wl,-dead_strip \
        -I Scripts/Native/Expand -I Scripts/Native "Tests/$test.cpp" "$work/reference.o" -o "$work/$test"
    "$work/$test"
done
