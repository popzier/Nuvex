#!/bin/bash
# Local scalar reference checks for the arm64 simulator kernels.
set -euo pipefail
cd "$(dirname "$0")/.."
ggml=.build/llama.cpp-b13721/ggml/src
if [[ ! -f "$ggml/ggml-common.h" ]]; then
    echo '需要 b13721 头文件。请先运行 Scripts/build-llama.sh iphonesimulator。' >&2
    exit 1
fi
for test in BF16Dot ExpertDot MoeSum; do
    xcrun --sdk macosx clang++ -arch arm64 -O3 -std=c++17 -march=armv8.2-a+dotprod+fp16 \
        -I Vendor/include -I "$ggml" "Tests/$test.cpp" -o ".build/$test"
    ".build/$test"
done
compiler=(xcrun --sdk macosx clang++ -arch arm64 -march=armv8.2-a+dotprod+fp16 -DNDEBUG -std=c++17 -O3
          -I "$ggml" -I "$ggml/../include" -I "$ggml/ggml-cpu" -I Scripts/Native)
"${compiler[@]}" -c "$ggml/ggml-cpu/arch/arm/repack.cpp" -o .build/q4-reference.o
for test in SingleQ4 SingleQ5 SingleQ8; do
    "${compiler[@]}" -Wl,-dead_strip "Tests/$test.cpp" .build/q4-reference.o -o ".build/$test"
    ".build/$test"
done

# The reference runs on macOS, where TARGET_OS_SIMULATOR is false and
# quants.c selects the original ARM kernels even with the patches applied.
xcrun --sdk macosx clang -arch arm64 -O3 -std=gnu11 -DNDEBUG -march=armv8.2-a+dotprod+fp16 \
    -I "$ggml" -I "$ggml/../include" -I "$ggml/ggml-cpu" \
    -c "$ggml/ggml-cpu/arch/arm/quants.c" -o .build/iq1-reference.o
experts=(IQ1M IQ1S IQ2 IQ1Rows IQ2Shared)
if [[ "${QWEN_SIM_MULTI_EXPERT:-1}" == 1 ]]; then
    experts+=(IQ1Multi IQ2Multi)
fi
for test in "${experts[@]}"; do
    "${compiler[@]}" -Wl,-dead_strip "Tests/$test.cpp" .build/iq1-reference.o -o ".build/test-$test"
    ".build/test-$test"
done
