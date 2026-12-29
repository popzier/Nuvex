#!/bin/bash
# Isolated experiment. Only --download contacts the pinned model host.
set -euo pipefail
cd "$(dirname "$0")/.."
file=DBlaze-FT-Qwen4-35B-A3B-q4_k_m.gguf
ref=4f54d2e66098c7875f8a507e6e45e29dc35318e8
sha=0089733ebf50360f4fa25348019d5408300bfe17fa53ab07659d7f93c9575792
mkdir -p .build/dflab
draft="$PWD/.build/dflab/$file"
check() {
    [[ -f "$1" && $(stat -f %z "$1") == 240358144 ]] && echo "$sha  $1" | shasum -a 256 -c -
}
if [[ ${1:-} == --download ]]; then
    if [[ ! -e "$draft" ]]; then
        tmp=$(mktemp "$draft.XXXXXX")
        trap 'rm -f "$tmp"' EXIT
        curl --fail --location --retry 2 --proto '=https' \
            "https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B/resolve/$ref/$file" -o "$tmp"
        check "$tmp" || { echo '草稿模型校验失败。' >&2; exit 1; }
        mv -n "$tmp" "$draft"
    fi
    check "$draft"
    exit
fi
depth=${2:-1}
[[ $# -le 2 && "$depth" =~ ^[1-7]$ ]] || {
    echo '用法  Scripts/benchmark-dflash.sh [输出上限 3-512] [草稿长度 1-7]' >&2
    exit 2
}
check "$draft" || {
    echo '草稿模型缺失或校验失败。运行 Scripts/benchmark-dflash.sh --download 可下载到 Mac 的 .build 目录。' >&2
    exit 1
}
# Four-row and larger verification graphs can change rounding on the stock
# GEMM path. Prefer the simulator's GEMV-compatible kernels where available.
if ((depth >= 3)) && [[ "${SIM_I8MM:-1}" == 1 &&
        "$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)" == 1 ]]; then
    export QWEN_DFLASH_PAIR="${QWEN_DFLASH_PAIR:-1}"
fi
xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 \
    -O3 -std=c++17 -DQWEN_DFLASH_PAIR -I Vendor/include -c Tests/SimulatorDFlash.cpp -o .build/sim-dflash.o
export QWEN_SIM_DFLASH="$draft" QWEN_DFLASH_DEPTH="$depth"
exec Scripts/benchmark-mtp.sh "${1:-64}"
