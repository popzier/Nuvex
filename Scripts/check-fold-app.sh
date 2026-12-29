#!/bin/bash
# Build the app with the measured direct expert kernels. Leave the additional
# 256 MiB cache off. Only the app uses the persistent cancellation callback.
set -euo pipefail
cd "$(dirname "$0")/.."
depth=${1:-}
out=${2:-}
if [[ ($# != 2 && $# != 3) || "$out" != .build/fold-check.* || ! -f "$out/packed.o" ||
      ! -x "$out/graph" || ! -f "$depth/team-mode" || $(cat "$depth/team-mode") != all ]] ||
      ! cmp -s "$out/repack.o" "$depth/repack.o"; then
    echo '用法  Scripts/check-fold-app.sh <线程实验 all 目录> <check-fold 目录> [check-stream、check-selection、check-matrix、check-paging、check-linear 或 check-gate 目录]' >&2
    exit 2
fi
# The dense kernel experiment and graph experiment are independent.
dir_base=$out
repack=$out/repack.o
packed=$out/packed.o
graph=""
cpu_source=$out
paging=""
linear=""
swift_extra=()
if [[ $# == 3 ]]; then
    dir_base=$3
    source_dir=$dir_base
    if [[ ( "$dir_base" == .build/matrix-check.* || "$dir_base" == .build/paging-check.* ||
            "$dir_base" == .build/linear-check.* || "$dir_base" == .build/gate-check.* ) && -f "$dir_base/sources" ]]; then
        source_dir=$(sed -n 3p "$dir_base/sources")
        if [[ "$source_dir" != .build/selection-check.* ]] ||
           ! head -2 "$dir_base/sources" | cmp -s - "$source_dir/sources"; then
            echo '实验记录与原图构建目录不符。' >&2
            exit 2
        fi
        if [[ "$dir_base" == .build/linear-check.* || "$dir_base" == .build/gate-check.* ]]; then
            [[ -x "$dir_base/depth" && -s "$dir_base/ggml-cpu.c" ]] || exit 2
            linear=Linear
            paging=off
            cpu_source=$dir_base
            repack=$dir_base/repack.o
            if [[ "$dir_base" == .build/gate-check.* ]]; then
                prev=$(cat "$dir_base/linear")
                [[ "$prev" == .build/linear-check.* && -s "$dir_base/exp.txt" && -s "$dir_base/ops.txt" ]] || exit 2
                cmp "$prev/sources" "$dir_base/sources"
                repack=$prev/repack.o
                linear=Gate
            fi
            [[ -s "$repack" ]] || exit 2
            swift_extra=(-D QWEN_PAGING -D QWEN_LIFT)
            unset SIMCTL_CHILD_QWEN_PAGING SIMCTL_CHILD_QWEN_LIFT
        elif [[ "$dir_base" == .build/paging-check.* ]]; then
            [[ -x "$dir_base/depth" && -s "$dir_base/ggml-cpu.c" ]] || exit 2
            cpu_source=$dir_base
            paging=${QWEN_PAGING_AB:-down}
            case "$paging" in
                rank|hint|touch|auto|down) ;;
                *) echo 'QWEN_PAGING_AB 应为 rank、hint、touch、auto 或 down。' >&2; exit 2 ;;
            esac
            swift_extra=(-D QWEN_PAGING)
            unset SIMCTL_CHILD_QWEN_PAGING
        else
            [[ -s "$dir_base/packed.o" ]] || exit 2
            packed=$dir_base/packed.o
        fi
    fi
    if ! printf '%s\n' "$depth" "$out" | cmp -s - "$source_dir/sources"; then
        echo '前两个目录须与独立实验使用的目录相同。' >&2
        exit 2
    fi
    if [[ "$dir_base" == .build/stream-check.* && -s "$dir_base/repack.o" && -s "$dir_base/dense.txt" ]]; then
        repack=$dir_base/repack.o
    elif [[ "$source_dir" == .build/selection-check.* && -s "$source_dir/model.o" && -s "$source_dir/graph.o" ]]; then
        graph=$source_dir
    else
        echo '请先执行对应的模拟器构建检查。' >&2
        exit 2
    fi
fi
dir=$(mktemp -d "$dir_base/app.XXXXXXXX")
echo "本次构建 $dir"
cp "$cpu_source/ggml-cpu.c" "$dir/"
patch -F0 -f -d "$dir" -p1 < Scripts/Native/Fold/poll.patch
python3 -B - "$dir" "$out" "$depth" "$paging" <<'PY'
from pathlib import Path
import shlex
import subprocess
import sys
d, out, depth = map(Path,sys.argv[1:4])
paging = sys.argv[4]
flags = Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make')
args = []
for line in flags.read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('C_DEFINES','C_INCLUDES','C_FLAGS'):
        args.extend(shlex.split(value))
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要使用带 I8MM 的模拟器编译参数')
compiler = ['xcrun', 'clang', '-I', out, '-I', depth, '-I', 'Scripts/Native/Expand',
            '-I', 'Scripts/Native/Depth', '-I', 'Tests', *args, '-DQWEN_EXTENDED_PAIR',
            '-DQWEN_FOLD', '-include', 'Tests/WorkerStop.h', '-c']
if paging:
    compiler.extend(['-I', 'Scripts/Native/Paging', '-I', 'Scripts/Native/Fold'])
    if paging != 'off':
        subprocess.run(compiler+['-DQWEN_PAGING_DEFAULT="off"',d/'ggml-cpu.c','-o',d/'off.o'],check=True)
    compiler.append(f'-DQWEN_PAGING_DEFAULT="{paging}"')
for option, file, name in [([], 'Scripts/Native/Fold/WorkerStop.c','stop'),
                            ([],d/'ggml-cpu.c','cpu'), (['-DQWEN_TEST_FUSION'],d/'ggml-cpu.c','test')]:
    subprocess.run(compiler+option+[file,'-o',d/(name+'.o')],check=True)
PY
support=("$dir/stop.o" "$packed" "$repack")
xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3 \
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I Tests -I Vendor/include -DQWEN_WORKER_STOP \
    Tests/Fusion.cpp "$dir/test.o" "${support[@]}" Vendor/iphonesimulator/libllama.a \
    -framework Accelerate -framework Foundation -o "$dir/fusion"
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$dir/fusion"
objects=("$dir/cpu.o" "${support[@]}")
if [[ -n "$graph" ]]; then
    objects+=("$graph/model.o" "$graph/graph.o")
fi
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -D QWEN_DEPTH -D QWEN_DEPTH_REGRESSION -D QWEN_WORKER_STOP \
    ${swift_extra[@]+"${swift_extra[@]}"} \
    -target arm64-apple-ios17.0-simulator -I Vendor/include -L Vendor/iphonesimulator \
    -import-objc-header Tests/WorkerStop.h Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/AppMTP.swift \
    "${objects[@]}" -lllama -o "$dir/engine"
model=$(python3 -B Scripts/verified-qwen4.py)
unset SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER SIMCTL_CHILD_QWEN_NO_POOL SIMCTL_CHILD_QWEN_MTP_FULL_VOCAB
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$dir/engine" "$model" 2>"$dir/engine.log" || {
    tail -15 "$dir/engine.log" >&2
    exit 1
}
build_simulator_app() {
    local dest=$1 flags="DEBUG QWEN_DEPTH QWEN_WORKER_STOP" links="" object
    if [[ "$dest" == Preview || -n "$paging" ]]; then flags+=" QWEN_COALESCED_PREVIEWS"; fi
    if [[ -n "$paging" ]]; then flags+=" QWEN_PAGING"; fi
    if [[ -n "$linear" ]]; then flags+=" QWEN_LIFT"; fi
    for object in "${objects[@]}"; do
        if [[ -n "$paging" && "$dest" == DD && "$object" == "$dir/cpu.o" ]]; then object=$dir/off.o; fi
        links+="\"$PWD/$object\" "
    done
    xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
        -derivedDataPath "$dir/$dest" -destination 'generic/platform=iOS Simulator' \
        ARCHS=arm64 SWIFT_OBJC_BRIDGING_HEADER="$PWD"/Tests/WorkerStop.h \
        "SWIFT_ACTIVE_COMPILATION_CONDITIONS=$flags" \
        "OTHER_LDFLAGS=$links\$(inherited)" build
    echo "模拟器 App  $dir/$dest/Build/Products/Debug-iphonesimulator/Nuvex.app"
}
if [[ -n "$linear" ]]; then
    build_simulator_app "$linear"
    exit 0
fi
build_simulator_app DD
if [[ -n "$paging" ]]; then
    build_simulator_app Paging
elif [[ ${QWEN_PREVIEW_AB:-0} == 1 ]]; then
    build_simulator_app Preview
fi
