#!/bin/bash
# Eight-row main-model experiment. Build both runners from the same wide
# source with the same threadpool. Never mix the four-row worker objects in.
set -euo pipefail
cd "$(dirname "$0")/.."
wide=${1:-}
if [[ $# != 1 || "$wide" != .build/depth-check.* || ! -x "$wide/depth" ||
    -f "$wide/team-mode" ]] || ! grep -q '^#define QWEN_WIDE 1' "$wide/ggml-cpu.c"; then
    echo '用法  Scripts/check-eight.sh <check-depth.sh --wide 输出目录>' >&2
    exit 2
fi
out=$(mktemp -d .build/eight-check.XXXXXXXX)
echo "本次构建 $out"
base=$out/control
mkdir "$base"
cp "$wide"/{ggml-cpu.c,DeltaState.h,FloatPair.h,repack.cpp,SmallOps.h} "$base/"
patch -F0 -f -d "$base" -p1 < Scripts/Native/Team/fusion.patch
python3 -B Scripts/Native/Team/prepare.py "$base" all
cp "$base"/{MultiQ4.h,PackedQ5.h,PackedQ8.h,repack.cpp} "$out/"
# Share only the header changes that split preparation from evaluation.
sed '/^--- a\/repack.cpp/,$d' Scripts/Native/Stream/shared.patch | patch -F0 -f -d "$out" -p1
patch -F0 -f -d "$out" -p1 < Scripts/Native/Stream/eight.patch
python3 -B - "$base" <<'PY'
from pathlib import Path
import shlex, subprocess, sys
base = Path(sys.argv[1])
flags = Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make')
args = []
for line in flags.read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('C_DEFINES', 'C_INCLUDES', 'C_FLAGS'):
        args.extend(shlex.split(value))
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要使用带 I8MM 的模拟器编译参数')
subprocess.run(['xcrun', 'clang', '-I', 'Scripts/Native/Depth', '-I', 'Tests', *args,
                '-DQWEN_EXTENDED_PAIR', '-c', base/'ggml-cpu.c', '-o', base/'cpu.o'],check=True)
PY
python3 -B Scripts/Native/Stream/build.py "$base" "$base" repack
python3 -B Scripts/Native/Stream/build.py "$base" "$out" instrumented repack
cpp=(xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I Tests -I Vendor/include -DQWEN_DEPTH
    -DQWEN_WIDE -DQWEN_EIGHT -DQWEN_STREAM -DQWEN_TEST_PAIR)
"${cpp[@]}" Tests/DenseRepack.cpp "$base/cpu.o" "$out/instrumented.o" Vendor/iphonesimulator/libllama.a \
    -framework Accelerate -framework Foundation -o "$out/dense"
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/dense"
swift=(xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_WIDE -D QWEN_EIGHT
    -target arm64-apple-ios17.0-simulator -I Vendor/include -L Vendor/iphonesimulator
    -import-objc-header Tests/Depth.h Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift "$base/cpu.o")
for dir in "$base" "$out"; do
    "${swift[@]}" "$dir/repack.o" -lllama -o "$dir/depth"
done
echo "编译及测试通过 $out"
