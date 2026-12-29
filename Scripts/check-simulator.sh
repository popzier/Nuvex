#!/bin/bash
# Run independent native checks against the installed arm64 simulator runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
Scripts/check-sampling.sh
fusion=1
if [[ "${QWEN_SIM_FUSION:-1}" == 0 || "${QWEN_SIM_DECODE:-1}" == 0 || "${QWEN_SIM_KERNELS:-1}" == 0 ]]; then
    fusion=0
fi
for test in Sync ExpertQueue DenseRepack GateUp DeltaState BatchExperts SmallOps; do
    xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3 -std=c++17 \
        -I Vendor/include "Tests/$test.cpp" Vendor/iphonesimulator/libllama.a \
        -framework Accelerate -framework Foundation -o ".build/test-$test"
    if [[ ( "$test" == SmallOps && ( "$fusion" == 0 || "${QWEN_SIM_STATE:-1}" == 0 || "${QWEN_SIM_ROWS:-1}" == 0 ) ) ||
          ( "$test" == GateUp && "$fusion" == 0 ) ||
          ( ( "$test" == BatchExperts || "$test" == DeltaState ) &&
            ( "$fusion" == 0 || "${QWEN_SIM_STATE:-1}" == 0 ) ) ]]; then
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/test-$test" --unfused
    else
        xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/test-$test"
    fi
done

src=.build/llama.cpp-b13721/ggml
if [[ -f "$src/src/ggml-cpu/ops.cpp" ]] && grep -q QWEN_SIM_RMS_ROWS "$src/src/ggml-cpu/ops.cpp"; then
    xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 -O3 -std=c++17 \
        -I "$src/src" -I "$src/src/ggml-cpu" -I "$src/include" Tests/RMSRows.cpp Vendor/iphonesimulator/libllama.a \
        -framework Accelerate -framework Foundation -o .build/test-RMSRows
    xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/test-RMSRows"
fi

xcrun --sdk iphonesimulator swiftc -O -D DEBUG -target arm64-apple-ios17.0-simulator \
    -I Vendor/include -L Vendor/iphonesimulator Core/Inference/Sources/NuvexInference/*.swift Backends/LlamaCpp/Apple/*.swift Tests/MemoryPolicy.swift \
    -lllama -o .build/test-memory
xcrun simctl spawn "${SIMULATOR_ID:-booted}" "$PWD/.build/test-memory"
