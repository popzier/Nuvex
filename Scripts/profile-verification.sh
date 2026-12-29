#!/bin/bash
# Single-process, simulator-only node timing. Keep the shipped library unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
cpu=.build/llama.cpp-b13721/ggml/src/ggml-cpu
flags=.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make
if [[ ! -f "$flags" || ! -f "$cpu/ggml-cpu.c" ]]; then
    echo '请先运行 Scripts/build-llama.sh iphonesimulator 准备源码与编译参数。' >&2
    exit 1
fi
suite=chat
limit=64
policy=mtp
reference=Docs/Measurements/sim-dflash-64-baseline.json
depth=""
fold=""
profile=()
extra=()
routes=0
packed=""
if [[ $# -ne 0 ]]; then
    if [[ $# == 2 && "$1" == --matrix && "$2" == .build/matrix-check.* &&
          -s "$2/packed.o" && -s "$2/sources" ]]; then
        graph=$(sed -n 3p "$2/sources")
        if [[ "$graph" != .build/selection-check.* ]] || ! head -2 "$2/sources" | cmp -s - "$graph/sources"; then
            echo '矩阵实验记录与图构建记录不符。' >&2
            exit 2
        fi
        packed=$2/packed.o
        set -- --selection "$graph"
    fi
    if [[ $# == 2 && "$1" == --selection && "$2" == .build/selection-check.* && -s "$2/sources" &&
          -s "$2/model.o" && -s "$2/graph.o" ]]; then
        depth=$(sed -n 1p "$2/sources")
        fold=$(sed -n 2p "$2/sources")
        [[ "$depth" == .build/depth-check.* && "$fold" == .build/fold-check.* && -s "$fold/packed.o" ]] || exit 2
        cpu=$fold
    elif [[ $# == 2 && ( "$1" == --depth || "$1" == --routes ) && "$2" == .build/depth-check.* && -x "$2/depth" ]]; then
        depth=$2
        cpu=$depth
    else
        echo '用法  Scripts/profile-verification.sh [--depth|--routes|--selection|--matrix 通过检查的构建目录]' >&2
        exit 2
    fi
    suite=code
    limit=256
    policy=mtp3
    reference=Docs/Measurements/sim-state-code-baseline.json
    profile=(--four)
    if [[ "$1" == --routes ]]; then
        routes=1
        profile=(--routes)
    fi
    extra=(-D QWEN_DEPTH -import-objc-header Tests/Depth.h "$depth/repack.o")
    if [[ -n "$fold" ]]; then
        profile=(--selection)
        extra+=("${packed:-$fold/packed.o}" "$2/model.o" "$2/graph.o")
    fi
fi
out=$(mktemp -d .build/verify-profile.XXXXXXXX)
echo "本次记录 $out"
model=$(python3 -B Scripts/verified-qwen4.py)
python3 -B Tests/TraceVerification.py ${profile[@]+"${profile[@]}"} --instrument "$cpu/ggml-cpu.c" > "$out/trace.c"
# Use the same target, ISA, SDK and ggml definitions as the application.
python3 -B - "$flags" "$out" "$depth" "$fold" <<'PY'
from pathlib import Path
import shlex
import subprocess
import sys
args = ["-I", sys.argv[3], "-I", "Scripts/Native/Depth", "-I", "Tests"] if sys.argv[3] else []
if sys.argv[4]:
    args = ["-I", sys.argv[4], "-I", "Scripts/Native/Expand", "-I", "Scripts/Native/Fold",
            "-DQWEN_EXTENDED_PAIR", "-DQWEN_FOLD", *args]
for line in Path(sys.argv[1]).read_text().splitlines():
    name, _, value = line.partition(" = ")
    if name in ("C_DEFINES", "C_INCLUDES", "C_FLAGS"):
        args.extend(shlex.split(value))
out = Path(sys.argv[2])
if not any("iPhoneSimulator" in a for a in args):
    sys.exit("没有找到模拟器编译参数")
subprocess.run(["xcrun", "clang", *args, "-c", out/"trace.c", "-o", out/"trace.o"], check=True)
PY
xcrun --sdk iphonesimulator swiftc -O -D DEBUG -target arm64-apple-ios17.0-simulator \
    -I Vendor/include -L Vendor/iphonesimulator Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift \
    ${extra[@]+"${extra[@]}"} "$out/trace.o" -lllama -o "$out/trace"
if [[ $routes -eq 1 ]]; then
    for task in code chat; do
        SIMCTL_CHILD_QWEN_BENCH_SUITE="$task" SIMCTL_CHILD_QWEN_MTP_BANDS=24 \
            xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/trace" "$model" 256 dynamic \
            >"$out/$task.json" 2>"$out/$task.log" || { tail -10 "$out/$task.log"; exit 1; }
        grep '^EXPERT|' "$out/$task.log" >"$out/$task.txt"
    done
    python3 -B Tests/TraceExpertRoutes.py "$out"
    exit
fi
SIMCTL_CHILD_QWEN_BENCH_SUITE="$suite" SIMCTL_CHILD_QWEN_MTP_BANDS=24 \
    xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/trace" "$model" "$limit" "$policy" \
    >"$out/trace.json" 2>"$out/trace.log" || { tail -10 "$out/trace.log"; exit 1; }
python3 -B Tests/CompareMTP.py "$reference" "$out/trace.json"
python3 -B Tests/TraceVerification.py ${profile[@]+"${profile[@]}"} "$out/trace.log"
