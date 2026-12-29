#!/bin/bash
# Verify Q4_K, Q5_K and Q8_0 GEMV on iOS. Standalone experiments override
# the archive's repack.cpp object without rebuilding or modifying the App.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --unpaired ) ]]; then
    echo '用法  Scripts/check-pair.sh [--unpaired]' >&2
    exit 2
fi
src=.build/llama.cpp-b13721/ggml
control=.build/lib-iphonesimulator/repack-unpaired.cpp
# Older builds have no snapshot and never installed the pair patches.
if [[ ! -f "$control" ]]; then control="$src/src/ggml-cpu/repack.cpp"; fi
if [[ ! -f "$control" || ! -f "$src/src/ggml-cpu/repack.h" ]] ||
        grep -q '^#define QWEN_SIM_PAIR ' "$control"; then
    echo '请先运行 Scripts/build-llama.sh iphonesimulator 以准备 b13721 源码。' >&2
    exit 1
fi
arch=armv8.2-a+dotprod+fp16
if [[ "${SIM_I8MM:-1}" == 1 && "$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)" == 1 ]]; then
    arch+=+i8mm
elif [[ "${1:-}" != --unpaired ]]; then
    echo '双行实验需要启用 I8MM 并使用支持 I8MM 的 Apple Silicon Mac。' >&2
    exit 1
fi
compiler=(xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0
          -O3 -std=c++17 -march="$arch")
includes=(-I "$src" -I "$src/src" -I "$src/src/ggml-cpu" -I "$src/include")
defines=(-DNDEBUG -DACCELERATE_LAPACK_ILP64 -DACCELERATE_NEW_LAPACK
         -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_ACCELERATE -DGGML_USE_CPU_REPACK
         -DGGML_USE_LLAMAFILE -D_DARWIN_C_SOURCE -D_XOPEN_SOURCE=600)
if [[ "${1:-}" == --unpaired ]]; then
    "${compiler[@]}" "${includes[@]}" "${defines[@]}" -c "$control" -o .build/unpaired-repack.o
    exit 0
fi
# Keep the local release source and bundled App library untouched.
work=.build/pair-src
cpu="$work/ggml/src/ggml-cpu"
mkdir -p "$cpu"
cp "$control" "$cpu/repack.cpp"
patch -f -d "$work" -p1 < Scripts/Native/pair.patch
if [[ "${QWEN_PAIR_FAST:-1}" == 1 ]]; then
    cp Scripts/Native/PairQ4.h "$cpu/PairQ4.h"
    patch -f -d "$work" -p1 < Scripts/Native/paired-dense.patch
else
    cp Scripts/Native/PairQ4Reference.h "$cpu/PairQ4.h"
fi
compiler+=(-I "$cpu" -I Scripts/Native "${includes[@]}")
tests=(PairQ4 PairQ5 PairQ8)
if [[ "${QWEN_PAIR_FAST:-1}" == 1 ]]; then tests+=(LaneQ4); fi
for test in "${tests[@]}"; do
    "${compiler[@]}" "Tests/$test.cpp" Vendor/iphonesimulator/libllama.a \
        -framework Accelerate -framework Foundation -o ".build/$test"
    xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/$test"
done
if [[ "${QWEN_DFLASH_PAIR:-0}" == 1 ]]; then
    "${compiler[@]}" "${defines[@]}" -DQWEN_DFLASH_PAIR -c "$cpu/repack.cpp" -o .build/dflash-repack.o
    exit 0
fi
"${compiler[@]}" "${defines[@]}" -DQWEN_EXTENDED_PAIR -c "$cpu/repack.cpp" -o .build/pair-repack.o
check_object=(.build/pair-repack.o)
if [[ "${QWEN_PAIR_FAST:-1}" == 1 ]]; then
    # A correct fallback gives identical answers. Require real dispatches in
    # a separate instrumented object without timing hooks in benchmarks.
    "${compiler[@]}" "${defines[@]}" -DQWEN_TEST_PAIR -c "$cpu/repack.cpp" -o .build/pair-test.o
    check_object=(-DQWEN_TEST_PAIR .build/pair-test.o)
fi
"${compiler[@]}" Tests/DenseRepack.cpp "${check_object[@]}" Vendor/iphonesimulator/libllama.a \
    -framework Accelerate -framework Foundation -o .build/test-paired-dense
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/test-paired-dense"
if [[ "${QWEN_CHECK_LANE:-0}" == 1 ]]; then
    if [[ "${QWEN_PAIR_FAST:-1}" != 1 ]] || ! grep -q '^#define QWEN_SIM_SINGLE ' "$cpu/repack.cpp"; then
        echo 'Q4_K 排布对照需要启用单行和双行内核。' >&2
        exit 1
    fi
    # Exercise both real upload paths. Include prompt GEMM and a single
    # leftover row, alongside the one- and two-row decode paths.
    cp "$cpu/repack.cpp" "$cpu/lane.cpp"
    patch -f "$cpu/lane.cpp" < Scripts/Native/lane.patch
    "${compiler[@]}" "${defines[@]}" -DQWEN_TEST_PAIR -c "$cpu/lane.cpp" -o "$work/lane.o"
    "${compiler[@]}" -DQWEN_TEST_PAIR Tests/DenseRepack.cpp "$work/lane.o" Vendor/iphonesimulator/libllama.a \
        -framework Accelerate -framework Foundation -o .build/test-lane-dense
    for kind in paired lane; do
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/test-$kind-dense" --layout \
            "$PWD/$work/$kind.pack" "$PWD/$work/$kind.out"
    done
    [[ -s "$work/paired.pack" && -s "$work/lane.pack" && -s "$work/paired.out" ]]
    if cmp -s "$work/paired.pack" "$work/lane.pack"; then
        echo '两个加载器生成了相同排布，无法验证新内核。' >&2
        exit 1
    fi
    cmp "$work/paired.out" "$work/lane.out"
    echo 'Q4_K 两种权重排布不同，计算结果逐位一致。'
fi
if [[ "${QWEN_MTP_PARALLEL:-0}" == 1 ]]; then
    cp "$src/src/ggml-cpu/ggml-cpu.c" "$cpu/"
    patch -f -d "$work" -p1 < Scripts/Native/parallel-quant.patch
    "${compiler[@]}" "${defines[@]}" -DQWEN_EXTENDED_PAIR -c "$cpu/repack.cpp" -o .build/parallel-repack.o
    xcrun --sdk iphonesimulator clang -arch arm64 -mios-simulator-version-min=17.0 \
        -O3 -std=gnu11 -march=armv8.2-a+dotprod+fp16+i8mm -I Scripts/Native \
        -I "$src" -I "$src/src" -I "$src/src/ggml-cpu" -I "$src/include" \
        "${defines[@]}" -c "$cpu/ggml-cpu.c" -o .build/parallel-ggml-cpu.o
fi
