#!/bin/bash
# Use the isolated standard depth build. Do not alter either static library.
set -euo pipefail
cd "$(dirname "$0")/.."
depth=${1:-}
if [[ $# != 1 || -f "$depth/team-mode" || ! -f "$depth/repack.o" || ! -f "$depth/FloatPair.h" ]] ||
    ! grep -q '^#define QWEN_DELTA_NO_SCRATCH ' "$depth/ggml-cpu.c" ||
    grep -q '^#define QWEN_WIDE ' "$depth/ggml-cpu.c"; then
    echo '用法  Scripts/check-expand.sh <Scripts/check-depth.sh 默认构建目录>' >&2
    exit 2
fi
cpu=.build/llama.cpp-b13721/ggml/src/ggml-cpu
flags=.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make
out=$(mktemp -d .build/expand-check.XXXXXXXX)
echo "本次检查 $out"
cp "$depth"/{ggml-cpu.c,SmallOps.h,FloatPair.h,DeltaState.h,repack.o} "$out/"
cp "$cpu/BatchExperts.h" "$cpu/arch/arm/quants.c" Scripts/Native/Expand/*.h "$out/"
patch -F0 -f -d "$out" -p1 < Scripts/Native/Expand/expand.patch
python3 -B - "$flags" "$out" "$cpu" <<'PY'
from pathlib import Path
import shlex
import subprocess
import sys
flags, out, cpu = map(Path, sys.argv[1:])
args = []
for line in flags.read_text().splitlines():
    key, _, value = line.partition(" = ")
    if key in ("C_DEFINES", "C_INCLUDES", "C_FLAGS"):
        args.extend(shlex.split(value))
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要使用带 I8MM 的模拟器编译参数')
for file, name in [('ggml-cpu.c','cpu'), ('quants.c','packed')]:
    subprocess.run(['xcrun', 'clang', '-I', out, '-I', 'Scripts/Native/Depth', '-I', 'Tests',
                    '-I', cpu/'arch/arm', *args, '-DQWEN_EXTENDED_PAIR', '-c', out/file,
                    '-o', out/(name + '.o')], check=True)
PY
objects=("$out/cpu.o" "$out/packed.o" "$out/repack.o")
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_EXPAND \
    -target arm64-apple-ios17.0-simulator -I Vendor/include -L Vendor/iphonesimulator \
    -import-objc-header Tests/Expand.h Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift \
    "${objects[@]}" -lllama -o "$out/expand"
Scripts/check-expanded-tiles.sh
model=$(python3 -B Scripts/verified-qwen4.py)
xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3 \
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I Tests -I Vendor/include -DQWEN_EXPAND \
    Tests/ReplayExperts.cpp "${objects[@]}" Vendor/iphonesimulator/libllama.a \
    -framework Accelerate -framework Foundation -o "$out/graph"
for rows in 2 3 4; do
    xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/graph" "$model" \
        "$PWD/Docs/Measurements/expert-routes/code.txt" "$rows"
done
echo "编译及测试通过 $out"
