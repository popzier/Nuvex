#!/bin/bash
# Build the expert kernels against an existing, verified QSA graph.
# Never install an app or change either platform library.
set -euo pipefail
cd "$(dirname "$0")/.."
sel=${1:-}
if [[ $# != 1 || "$sel" != .build/selection-check.* || ! -s "$sel/sources" ||
      ! -x "$sel/depth" || ! -s "$sel/digests.txt" || ! -s "$sel/steps.txt" ]]; then
    echo '用法  Scripts/check-matrix.sh <check-selection 目录>' >&2
    exit 2
fi
team=$(sed -n 1p "$sel/sources")
fold=$(sed -n 2p "$sel/sources")
if [[ "$team" != .build/depth-check.* || "$fold" != .build/fold-check.* ||
      ! -s "$fold/cpu.o" || ! -s "$fold/packed.o" ]] || ! cmp -s "$fold/repack.o" "$team/repack.o"; then
    echo '原构建的线程对象与重排对象不匹配。' >&2
    exit 2
fi
device=${SIMULATOR_ID:-booted}
out=$(mktemp -d .build/matrix-check.XXXXXXXX)
echo "本次构建 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
python3 -B Scripts/Native/Matrix/prepare.py "$fold" "$out"
Scripts/check-expanded-tiles.sh --fold "$out" | tee "$out/checks.txt"
python3 -B Scripts/Native/Matrix/replay.py "$team" "$fold" "$out"
objects=("$fold/cpu.o" "$out/packed.o" "$fold/repack.o" "$sel/model.o" "$sel/graph.o")
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -target arm64-apple-ios17.0-simulator \
    -I Vendor/include -L Vendor/iphonesimulator -import-objc-header Tests/Depth.h \
    Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift "${objects[@]}" -lllama -o "$out/depth"
xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3 \
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I Tests -I Vendor/include Tests/QSABoundary.cpp \
    "${objects[@]}" Vendor/iphonesimulator/libllama.a -framework Accelerate -framework Foundation -o "$out/boundary"
trap 'rm "$out/scores" 2>/dev/null || true' EXIT
xcrun simctl spawn "$device" "$PWD/$out/boundary" "$model" "$PWD/$out/scores" \
    >"$out/steps.txt" 2>"$out/boundary.log" || { tail -12 "$out/boundary.log"; exit 1; }
cmp "$sel/steps.txt" "$out/steps.txt"
[[ $(stat -f %z "$out/scores") == $((86 * 248320 * 4)) ]]
shasum -a 256 "$out/scores" |awk '{print $1}' > "$out/digest.txt"
head -1 "$sel/digests.txt" |cmp - "$out/digest.txt"
tail -1 "$out/steps.txt"
for task in code chat; do
    for rows in 2 3 4; do
        if [[ "$task" == chat && "$rows" != 2 ]]; then continue; fi
        log="$out/$task-$rows"
        xcrun simctl spawn "$device" "$PWD/$out/replay" "$model" \
            "$PWD/Docs/Measurements/expert-routes/$task.txt" "$rows" 24 0 1 \
            > "$log.txt" 2>"$log.log" || { tail -8 "$log.log"; exit 1; }
        grep '^rows=' "$log.txt"
    done
done
printf '%s\n' "$team" "$fold" "$sel" > "$out/sources"
