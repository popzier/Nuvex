#!/bin/bash
# Standalone, simulator-only paired trial with no app installation or downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
limit=${1:-64}
[[ $# -le 1 && "$limit" =~ ^[1-9][0-9]{0,2}$ ]] && ((limit>=3 && limit<=512)) || {
    echo '用法  Scripts/benchmark-mtp.sh [回复上限 3-512]' >&2
    exit 2
}
mkdir -p .build
device=${SIMULATOR_ID:-booted}
case "${QWEN_BENCH_SUITE:-chat}" in
    chat) base=".build/sim-mtp-$limit" ;;
    code) base=".build/sim-mtp-code-$limit" ;;
    *) echo 'QWEN_BENCH_SUITE 应为 chat 或 code。' >&2; exit 2 ;;
esac
export SIMCTL_CHILD_QWEN_BENCH_SUITE="${QWEN_BENCH_SUITE:-chat}"
model=$(python3 Scripts/verified-qwen4.py)
compiler=(xcrun --sdk iphonesimulator swiftc -O -D DEBUG -target arm64-apple-ios17.0-simulator
          -I Vendor/include -L Vendor/iphonesimulator Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/SimulatorMTP.swift)
compare_pair=0
if [[ "${QWEN_MTP_PAIR:-0}" == 1 || "${QWEN_MTP_EXTENDED:-0}" == 1 || "${QWEN_MTP_PARALLEL:-0}" == 1 ]]; then
    compare_pair=1
fi
# For a paired A/B trial always link the original batch path first. A plain
# MTP run uses the installed library unless explicitly asked for that control.
control_compiler=("${compiler[@]}")
if [[ "$compare_pair" == 1 || -n "${QWEN_SIM_DFLASH:-}" || "${QWEN_MTP_UNPAIRED:-0}" == 1 ]]; then
    Scripts/check-pair.sh --unpaired
    control_compiler+=(.build/unpaired-repack.o)
fi
"${control_compiler[@]}" -lllama -o .build/sim-mtp
run() {
    local name=$1 binary=$2 policy=$3 control=${4:-baseline}
    local prefix="$base-$name"
    echo "运行 $name"
    xcrun simctl spawn "$device" "$PWD/.build/$binary" "$model" "$limit" "$policy" \
        > "$prefix.json" 2> "$prefix.log" || { tail -25 "$prefix.log" >&2; exit 1; }
    if [[ "$policy" != baseline ]]; then
        python3 Tests/CompareMTP.py "$base-$control.json" "$prefix.json"
    fi
}
run baseline sim-mtp baseline
if [[ "${QWEN_SIM_LOOKAHEAD:-0}" == 1 ]]; then
    "${control_compiler[@]}" .build/lookahead.o -lllama -o .build/sim-lookahead
    unset SIMCTL_CHILD_QWEN_LES_TOUCH
    export SIMCTL_CHILD_QWEN_LES_K="$QWEN_LES_K"
    modes=(advise touch)
    if [[ "$QWEN_LES_K" == 0 ]]; then modes=(predict); fi
    for mode in "${modes[@]}"; do
        if [[ "$mode" == touch ]]; then export SIMCTL_CHILD_QWEN_LES_TOUCH=1; fi
        label="les-$mode-$QWEN_LES_K"
        run "$label" sim-lookahead baseline
        prefix="$base-$label"
        python3 Tests/CompareLookahead.py "$base-baseline.json" \
            "$prefix.json" "$prefix.log" --budget "$QWEN_LES_K"
    done
    exit 0
fi
if [[ -n "${QWEN_SIM_DFLASH:-}" ]]; then
    draftFlags=(-D DFLASH -import-objc-header Tests/DFlash.h Tests/DFlash.swift .build/sim-dflash.o)
    export SIMCTL_CHILD_QWEN_DRAFT_PATH="$QWEN_SIM_DFLASH"
    if [[ "${QWEN_DFLASH_PAIR:-0}" == 1 ]]; then
        Scripts/check-pair.sh
        "${compiler[@]}" "${draftFlags[@]}" .build/dflash-repack.o -lllama -o .build/sim-dflash-pair
        run "dflash$QWEN_DFLASH_DEPTH-pair" sim-dflash-pair "dflash$QWEN_DFLASH_DEPTH"
    else
        "${control_compiler[@]}" "${draftFlags[@]}" -lllama -o .build/sim-dflash
        run "dflash$QWEN_DFLASH_DEPTH" sim-dflash "dflash$QWEN_DFLASH_DEPTH"
    fi
    exit 0
fi
run mtp sim-mtp mtp
if [[ "$compare_pair" == 1 ]]; then
    Scripts/check-pair.sh
    "${compiler[@]}" .build/pair-repack.o -lllama -o .build/sim-mtp-pair
    run pair-baseline sim-mtp-pair baseline
    python3 Tests/CompareMTP.py --ordinary "$base-baseline.json" "$base-pair-baseline.json"
    run pair sim-mtp-pair mtp pair-baseline
    if [[ "${QWEN_MTP_EXTENDED:-0}" == 1 ]]; then
        for mode in mtp2 mtp3 confident adaptive lookup; do
            run "pair-$mode" sim-mtp-pair "$mode" pair-baseline
        done
    fi
    if [[ "${QWEN_MTP_PARALLEL:-0}" == 1 ]]; then
        "${compiler[@]}" .build/parallel-repack.o .build/parallel-ggml-cpu.o -lllama -o .build/sim-mtp-parallel
        run parallel sim-mtp-parallel mtp pair-baseline
    fi
fi
