#!/bin/bash
# Compile and test the standalone multi-proposal simulator runner. Source,
# static archive, phone and installed app are all left untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
tests=()
if [[ $# == 1 && "$1" == --wide ]]; then
    tests=(-DQWEN_WIDE)
elif [[ $# != 0 ]]; then
    echo '用法  Scripts/check-depth.sh [--wide]' >&2
    exit 2
fi
cpu=.build/llama.cpp-b13721/ggml/src/ggml-cpu
flags=.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make
if [[ ! -f "$flags" || ! -f "$cpu/repack.cpp" ]] ||
    ! grep -q '^#define QWEN_SIM_PAIR ' "$cpu/repack.cpp" ||
    ! grep -q '^#define QWEN_SIM_VERIFY ' "$cpu/ggml-cpu.c" ||
    grep -q '^#define QWEN_SIM_LANE ' "$cpu/repack.cpp" ||
    [[ "$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)" != 1 ]]; then
    echo '多候选测试需要支持 I8MM 的 Mac。请先用默认参数运行 Scripts/build-llama.sh iphonesimulator。' >&2
    exit 1
fi
out=$(mktemp -d .build/depth-check.XXXXXXXX)
echo "本次检查 $out"
cp "$cpu"/{ggml-cpu.c,SmallOps.h,FloatPair.h,DeltaState.h,repack.cpp} "$out/"
patch -f -d "$out" -p1 < Scripts/Native/Depth/depth.patch
if [[ ${1:-} == --wide ]]; then
    patch -f -d "$out" -p1 < Scripts/Native/Depth/wide.patch
fi
core=${QWEN_DEPTH_CORE:-1}
if [[ "$core" == 1 ]]; then
    patch -F0 -f -d "$out" -p1 < Scripts/Native/Depth/guard.patch
    tests+=(-DQWEN_DEPTH_CORE=1 -DQWEN_DELTA_NO_SCRATCH=1)
fi
team=${QWEN_DEPTH_TEAM:-off}
if [[ "$team" != off ]]; then
    if [[ "$core" != 1 || $# != 0 || ! "$team" =~ ^(sync|fusion|dense|compute|all)$ ]]; then
        echo '线程与投影实验需要默认的多候选构建。可选 sync、dense、fusion、compute、all。' >&2
        exit 2
    fi
    if [[ "$team" == all || "$team" == fusion ]]; then
        patch -F0 -f -d "$out" -p1 < Scripts/Native/Team/fusion.patch
    fi
fi
python3 -B - "$flags" "$out" "$core" "${1:-}" "$team" <<'PY'
from pathlib import Path
import shlex
import subprocess
import sys

flags, out = map(Path, sys.argv[1:3])
if sys.argv[3] == '1':
    # Apply the same Q5_K dispatch to the standard and optional wide graphs.
    repack = out / 'repack.cpp'
    code = repack.read_text()
    for old, new, count in (('#include "MultiQ5.h"', '#include "PackedQ5.h"', 1),
                            ('qwen_pair5::multiply', 'qwen_packed5::pair', 2),
                            ('qwen_multi5::multiply', 'qwen_packed5::multiply', 1)):
        if code.count(old) != count:
            sys.exit(f'请检查重排投影的调用位置 {old}')
        code = code.replace(old, new)
    repack.write_text(code)
    # Keep the core mode in the generated sources so profiling and replay
    # builds use the same recurrence and projection paths as the app.
    cpu = out / 'ggml-cpu.c'
    defines = '#define QWEN_DELTA_NO_SCRATCH 1\n'
    if sys.argv[4] == '--wide':
        defines += '#define QWEN_WIDE 1\n'
    cpu.write_text(defines + cpu.read_text())
    pair = out / 'FloatPair.h'
    original, marker, _ = pair.read_text().partition('static bool qwen_pair_float(')
    if not marker or 'qwen_bf_two(' not in original:
        sys.exit('请检查浮点投影函数')
    pair.write_text(original + '#include "FloatCore.h"\n')
if sys.argv[5] != 'off':
    subprocess.run([sys.executable, '-B', 'Scripts/Native/Team/prepare.py', out, sys.argv[5]], check=True)
for lang, source, name in [('C', 'ggml-cpu.c', 'cpu'), ('CXX', 'repack.cpp', 'repack')]:
    args = []
    for line in flags.read_text().splitlines():
        key, _, value = line.partition(" = ")
        if key in [lang + suffix for suffix in ('_DEFINES', '_INCLUDES', '_FLAGS')]:
            args.extend(shlex.split(value))
    if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
        sys.exit('需要使用带 I8MM 的模拟器编译参数')
    compiler = ['xcrun', 'clang' if lang == 'C' else 'clang++', '-I', 'Scripts/Native/Depth',
                '-I', 'Tests', *args, '-DQWEN_EXTENDED_PAIR', '-c', out/source]
    subprocess.run(compiler + ['-o', out/(name + '.o')], check=True)
    if lang == 'CXX':
        subprocess.run(compiler + ['-DQWEN_TEST_PAIR', '-o', out/'instrumented.o'], check=True)
    elif sys.argv[3] == '1':
        subprocess.run(compiler + ['-DQWEN_TEST_BF_EXPAND', '-o', out/'testfloat.o'], check=True)
        if sys.argv[5] in ('all', 'fusion'):
            subprocess.run(compiler + ['-DQWEN_TEST_FUSION', '-o', out/'fusion.o'], check=True)
PY
compiler=(xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -DQWEN_DEPTH -I "$out" -I Tests -I Scripts/Native/Depth
    -I "$cpu" -I "$cpu/.." -I Vendor/include)
cases=(MultiQ4 MultiQ5 MultiQ8 DenseRepack DeltaState SmallOps)
if [[ "$core" == 1 ]]; then cases+=(ExactProjection DeltaMulti); fi
if [[ "$team" == all || "$team" == compute || "$team" == dense ]]; then
    tests+=(-DQWEN_TEST_PACKED4)
    cases+=(PackedQ8)
fi
if [[ "$team" == all || "$team" == fusion ]]; then cases+=(Fusion); fi
if [[ "$team" == all || "$team" == compute || "$team" == sync ]]; then
    xcrun --sdk iphonesimulator clang -arch arm64 -mios-simulator-version-min=17.0 -O3 \
        -I "$out" -std=c11 Tests/Phases.c -o "$out/Phases"
    xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/Phases"
    cases+=(TeamPool)
fi
for test in "${cases[@]}"; do
    objects=("$out/cpu.o" "$out/repack.o")
    args=()
    if [[ "$test" == DenseRepack ]]; then objects=(-DQWEN_TEST_PAIR "$out/cpu.o" "$out/instrumented.o"); fi
    if [[ "$test" == Fusion ]]; then objects=("$out/fusion.o" "$out/repack.o"); fi
    if [[ "$test" == SmallOps ]]; then
        args=(--float-multi)
        if [[ "$core" == 1 ]]; then objects=("$out/testfloat.o" "$out/repack.o"); fi
    fi
    "${compiler[@]}" ${tests[@]+"${tests[@]}"} "Tests/$test.cpp" "${objects[@]}" Vendor/iphonesimulator/libllama.a \
        -framework Accelerate -framework Foundation -o "$out/$test"
    xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/$test" ${args[@]+"${args[@]}"}
done
python3 -B Tests/TestCompareMTP.py
python3 -B Tests/TestDepth.py
swift=(xcrun --sdk iphonesimulator swiftc -O -D DEBUG -target arm64-apple-ios17.0-simulator
    -I Vendor/include -L Vendor/iphonesimulator Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift)
"${swift[@]}" -lllama -o "$out/control"
if [[ ${1:-} == --wide ]]; then swift+=(-D QWEN_WIDE); fi
"${swift[@]}" -D QWEN_DEPTH -import-objc-header Tests/Depth.h "$out/cpu.o" "$out/repack.o" -lllama -o "$out/depth"
echo "编译及测试通过 $out"
