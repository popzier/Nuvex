#!/bin/bash
# Replay actual target-model routes. The test build is separate from the app and simulator archive.
set -euo pipefail
cd "$(dirname "$0")/.."
depth=${1:-}
cpu=.build/llama.cpp-b13721/ggml/src/ggml-cpu
flags=.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make
if [[ $# != 1 || "$depth" != .build/depth-check.* || ! -x "$depth/depth" ||
      ! -f "$flags" ]] || ! grep -q '^#define QWEN_SIM_MULTI_EXPERT ' "$depth/ggml-cpu.c"; then
    echo '请提供已开启多输入专家计算的 Scripts/check-depth.sh 构建目录。' >&2
    exit 2
fi
model=$(python3 -B Scripts/verified-qwen4.py)
out=$(mktemp -d .build/expert-tiles.XXXXXXXX)
echo "记录目录 $out"
cp "$depth/ggml-cpu.c" "$out/cpu.c"
cmp Scripts/Native/BatchExperts.h "$cpu/BatchExperts.h"
python3 -B - "$flags" "$out" "$depth" <<'PY'
from pathlib import Path
import shlex
import subprocess
import sys
flags, out, depth = map(Path, sys.argv[1:])
# Instrument this process only. Bit 0 enables joint unpacking and bit 1
# enables round-robin scheduling. The worker-0 marker is set once per path.
src = Path('Scripts/Native/BatchExperts.h').read_text()
def replace(old, new, count=1):
    global src
    if src.count(old) != count:
        raise SystemExit("请检查 BatchExperts.h 的调用位置")
    src = src.replace(old, new)
replace("const bool rotate = nt >= 3;", "const bool rotate = (replay_mode & 2) && nt >= 3;", 2)
replace("if (second >= 0 &&", "if ((replay_mode & 1) && second >= 0 &&")
replace("if (w->type == GGML_TYPE_IQ2_XXS && partner", "if ((replay_mode & 1) && w->type == GGML_TYPE_IQ2_XXS && partner")
for flag, needle in [(1, "float gate_tmp[4][height]"), (2, "float *outputs[4];")]:
    replace(needle, f"if (p->ith == 0) replay_used |= {flag};\n                " + needle)
(out / 'BatchExperts.h').write_text("""
static unsigned replay_used;
static int replay_mode;
unsigned qwen_multis_used(void);
void qwen_set_schedule(int setting);
unsigned qwen_multis_used(void) { return replay_used; }
void qwen_set_schedule(int setting) { replay_mode = setting; }
""" + src)
args = ["-I", str(depth), "-I", "Scripts/Native/Depth", "-I", "Tests"]
for line in flags.read_text().splitlines():
    name, _, value = line.partition(" = ")
    if name in ("C_DEFINES", "C_INCLUDES", "C_FLAGS"):
        args.extend(shlex.split(value))
if not any("iPhoneSimulator" in a for a in args):
    sys.exit("没有找到模拟器编译参数")
subprocess.run(["xcrun", "clang", *args, "-DQWEN_EXTENDED_PAIR", "-c", out/"cpu.c", "-o", out/"cpu.o"], check=True)
PY
xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3 \
    -std=c++17 -march=armv8.2-a+dotprod+fp16+i8mm -I Tests -I Vendor/include \
    Tests/ReplayExperts.cpp "$out/cpu.o" "$depth/repack.o" Vendor/iphonesimulator/libllama.a \
    -framework Accelerate -framework Foundation -o "$out/replay"
trial() {
    local task=$1 rows=$2 batches=$3
    shift 3
    xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/$out/replay" "$model" \
        "$PWD/Docs/Measurements/expert-routes/$task.txt" "$rows" "$batches" "$@"
}
for order in forward reverse; do
    modes=(0 3 1 2)
    if [[ "$order" == reverse ]]; then modes=(2 1 3 0); fi
    trial code 4 32 "${modes[@]}"
    trial code 3 24 "${modes[@]}"
    trial chat 2 24 "${modes[@]}"
done | tee "$out/report.txt"
