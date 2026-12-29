#!/bin/bash
# Rebuild the arm64 static library for iPhone and Apple Silicon simulators.
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD"
prefix_flags="-ffile-prefix-map='$base'=/build/nuvex -fdebug-prefix-map='$base'=/build/nuvex"
tag=b13721
archive="$base/.build/llama-src.tar.gz"
mkdir -p .build Vendor/include
if [[ ! -f "$archive" ]]; then
    curl --fail --location --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/$tag" -o "$archive"
fi
echo "9e90a833fc0f54b0fa29fd51b6589048c8566c303c1bc4f559c4147dc101a482  $archive" | shasum -a 256 -c -
tar -xzf "$archive" -C .build
src="$base/.build/llama.cpp-$tag"
# The upstream CPU loader issues MADV_WILLNEED for the entire non-PLE shard.
# Keep all mmap regions demand-paged on iOS. PLE row prefetch is unaffected.
sed -i '' 's/ml.init_mappings(prefetch, /ml.init_mappings(prefetch \&\& act_gpu_layers > 0, /' "$src/src/llama-model.cpp"
grep -q 'ml.init_mappings(prefetch && act_gpu_layers > 0,' "$src/src/llama-model.cpp"
cp "$src"/include/llama.h "$src"/ggml/include/{ggml,ggml-alloc,ggml-backend,ggml-opt,ggml-cpu,gguf}.h Vendor/include/
cp "$src"/LICENSE Vendor/llama-LICENSE.txt
cat > Vendor/include/module.modulemap <<'MODULE'
module llama [system] {
    header "llama.h"
    header "QwenSim.h"
    link "c++"
    link framework "Accelerate"
    link framework "Metal"
    export *
}
MODULE
if [[ $# -eq 0 ]]; then set -- iphoneos iphonesimulator; fi
for platform in "$@"; do
    case "$platform" in
        iphoneos|iphonesimulator) ;;
        *) echo "仅支持 iphoneos 和 iphonesimulator"; exit 2 ;;
    esac
    if [[ "$platform" == iphoneos && -f .build/phone-mtp/source/CMakeLists.txt ]]; then
        bash Scripts/Native/Phone/build-native.sh
        cp .build/phone-mtp/libllama.a Vendor/iphoneos/libllama.a
        continue
    fi
    dst="$base/.build/lib-$platform"
    arch=armv8.2-a+dotprod+fp16
    metal=OFF
    pair=0
    rows=0
    verify=0
    extra=()
    # M1 Macs lack I8MM. A local simulator build can match the host's ISA.
    if [[ "$platform" == "iphoneos" || "${SIM_I8MM:-$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)}" == 1 ]]; then
        arch=armv8.2-a+dotprod+fp16+i8mm
    fi
    if [[ "$platform" == "iphoneos" ]]; then
        metal=ON
        extra=("$dst/ggml/src/ggml-metal/libggml-metal.a")
    elif [[ "${QWEN_SIM_KERNELS:-1}" == 1 ]]; then
        # Apply only to the freshly unpacked, SHA-256 checked release. The
        # patches themselves are also guarded with TARGET_OS_SIMULATOR.
        cp Scripts/Native/BF16Dot.h "$src/ggml/src/ggml-cpu/"
        cp Scripts/Native/ExpertDot.h "$src/ggml/src/ggml-cpu/arch/arm/"
        patch -f -d "$src" -p1 < Scripts/Native/bf16.patch
        patch -f -d "$src" -p1 < Scripts/Native/experts.patch
        if [[ "${QWEN_SIM_DECODE:-1}" == 1 ]]; then
            cp Scripts/Native/SingleQ4.h "$src/ggml/src/ggml-cpu/"
            cp Scripts/Native/MoeSum.h "$src/src/"
            patch -f -d "$src" -p1 < Scripts/Native/single.patch
            if [[ "${QWEN_SIM_Q5:-1}" == 1 ]]; then
                cp Scripts/Native/SingleQ5.h "$src/ggml/src/ggml-cpu/"
                patch -f -d "$src" -p1 < Scripts/Native/single-q5.patch
            fi
            patch -f -d "$src" -p1 < Scripts/Native/moe-sum.patch
            # One-token CPU fast paths. The lookahead experiment is built
            # separately, so production code has no asynchronous page reader.
            if [[ "${QWEN_SIM_FUSION:-1}" == 1 ]]; then
                cp Scripts/Native/IQ1{M,S}.h "$src/ggml/src/ggml-cpu/arch/arm/"
                cp Scripts/Native/GateUp.h "$src/ggml/src/ggml-cpu/"
                patch -f -d "$src" -p1 < Scripts/Native/iq.patch
                patch -f -d "$src" -p1 < Scripts/Native/gate.patch
                patch -f -d "$src" -p1 < Scripts/Native/dense.patch
                if [[ "${QWEN_SIM_STATE:-1}" == 1 ]]; then
                    cp Scripts/Native/IQ2.h "$src/ggml/src/ggml-cpu/arch/arm/"
                    cp Scripts/Native/{BatchExperts,DeltaState}.h "$src/ggml/src/ggml-cpu/"
                    patch -f -d "$src" -p1 < Scripts/Native/iq2.patch
                    patch -f -d "$src" -p1 < Scripts/Native/batch.patch
                    patch -f -d "$src" -p1 < Scripts/Native/delta.patch
                    if [[ "${QWEN_SIM_ROWS:-1}" == 1 ]]; then
                        rows=1
                        cp Scripts/Native/IQ2Rows.h "$src/ggml/src/ggml-cpu/arch/arm/"
                        cp Scripts/Native/{SmallOps,SingleQ8}.h "$src/ggml/src/ggml-cpu/"
                        patch -f -d "$src" -p1 < Scripts/Native/rows.patch
                        if [[ "${QWEN_SIM_DRAFT_HEAD:-1}" == 1 ]]; then
                            patch -f -d "$src" -p1 < Scripts/Native/draft-head.patch
                        fi
                        if [[ "${QWEN_SIM_IQ1_ROWS:-1}" == 1 ]]; then
                            cp Scripts/Native/IQ1Rows.h "$src/ggml/src/ggml-cpu/arch/arm/"
                            patch -f -d "$src" -p1 < Scripts/Native/iq1-rows.patch
                        fi
                        if [[ "${QWEN_SIM_VERIFY:-1}" == 1 ]]; then
                            verify=1
                            cp Scripts/Native/FloatPair.h "$src/ggml/src/ggml-cpu/"
                            patch -f -d "$src" -p1 < Scripts/Native/verify.patch
                            patch -f -d "$src" -p1 < Scripts/Native/rms.patch
                        fi
                        if [[ "${QWEN_SIM_IQ2_SHARED:-$verify}" == 1 ]]; then
                            cp Scripts/Native/IQ2Shared.h "$src/ggml/src/ggml-cpu/arch/arm/"
                            patch -f -d "$src" -p1 < Scripts/Native/iq2-shared.patch
                            if [[ "${QWEN_SIM_IQ1_ROWS:-1}" == 1 && "${QWEN_SIM_MULTI_EXPERT:-1}" == 1 ]]; then
                                cp Scripts/Native/{IQ1Multi,IQ2Multi}.h "$src/ggml/src/ggml-cpu/arch/arm/"
                                patch -f -d "$src" -p1 < Scripts/Native/multi-expert.patch
                            fi
                        fi
                    fi
                    if [[ "$arch" == *+i8mm ]]; then pair=${QWEN_SIM_PAIR:-1}; fi
                fi
            fi
            # Isolated expert timing improved, but three whole-app long
            # runs did not outperform the unmodified scheduler.
            if [[ "${QWEN_SIM_QUEUE:-0}" == 1 ]]; then
                patch -f -d "$src" -p1 < Scripts/Native/queue.patch
            fi
        fi
        Scripts/check-native.sh
    fi
    # Unpacking the upstream archive resets source dates. Invalidate patched
    # objects even when switching back to the unmodified CPU kernels.
    if [[ "$platform" == "iphonesimulator" ]]; then
        # Save the exact single-row and upstream batch paths for standalone
        # controls, including builds with the state or decode kernels disabled.
        mkdir -p "$dst"
        cp "$src/ggml/src/ggml-cpu/repack.cpp" "$dst/repack-unpaired.cpp"
        if [[ "$pair" == 1 ]]; then
            # No experimental multi-proposal or DFlash code in the App.
            cp Scripts/Native/PairQ{4,5,8}.h "$src/ggml/src/ggml-cpu/"
            if [[ "$verify" == 0 ]]; then
                sed -i '' '1i\
#define QWEN_PAIR_LEGACY 1
' "$src/ggml/src/ggml-cpu/PairQ4.h"
            fi
            patch -f -d "$src" -p1 < Scripts/Native/pair.patch
            patch -f -d "$src" -p1 < Scripts/Native/paired-dense.patch
            # A layout change requires matching pack, GEMV, pair and GEMM
            # functions. Keep the standalone control on the old layout.
            if [[ "$rows" == 1 && "${QWEN_SIM_LANE:-0}" == 1 ]]; then
                cp Scripts/Native/LaneQ4.h "$src/ggml/src/ggml-cpu/"
                patch -f -d "$src" -p1 < Scripts/Native/lane.patch
            fi
        fi
        cp "$src/ggml/src/ggml-cpu/repack.cpp" "$dst/repack-all-experts.cpp"
        if [[ "$pair" == 1 && "${QWEN_SIM_MTP_MAP:-1}" == 1 ]]; then
            patch -f -d "$src" -p1 < Scripts/Native/mtp-mapped.patch
        fi
        touch "$src/ggml/src/ggml-cpu/ops.cpp"
        touch "$src/ggml/src/ggml-cpu/vec.cpp" "$src/ggml/src/ggml-cpu/arch/arm/quants.c"
        touch "$src/ggml/src/ggml-cpu/repack.cpp" "$src/src/llama-graph.cpp"
        touch "$src/ggml/src/ggml-cpu/ggml-cpu.c" "$src/src/models/qwen4exp.cpp"
    fi
    cmake -S "$src" -B "$dst" -G "Unix Makefiles" \
        -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT="$(xcrun --sdk "$platform" --show-sdk-path)" \
        -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
        "-DCMAKE_C_FLAGS=$prefix_flags" "-DCMAKE_CXX_FLAGS=$prefix_flags" \
        -DGGML_CPU_ARM_ARCH="$arch" -DGGML_OPENMP=OFF -DGGML_METAL="$metal" -DGGML_METAL_EMBED_LIBRARY=ON \
        -DGGML_ACCELERATE=ON -DGGML_BLAS=OFF -DGGML_CCACHE=OFF \
        -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_MTMD=OFF
    cmake --build "$dst" --parallel "${JOBS:-8}" --target llama
    mkdir -p "Vendor/$platform"
    libs=("$dst"/src/libllama.a "$dst"/ggml/src/{libggml,libggml-base,libggml-cpu}.a)
    if [[ "$platform" == "iphonesimulator" ]]; then
        xcrun --sdk iphonesimulator clang++ -arch arm64 -mios-simulator-version-min=17.0 \
            -std=c++17 -O3 "-ffile-prefix-map=$base=/build/nuvex" "-fdebug-prefix-map=$base=/build/nuvex" \
            -I Vendor/include -c Scripts/Native/Sampling.cpp -o "$dst/QwenSampling.o"
        libs+=("$dst/QwenSampling.o")
    fi
    if [[ "$metal" == "ON" ]]; then libs+=("${extra[@]}"); fi
    xcrun libtool -static -o "Vendor/$platform/libllama.a" "${libs[@]}"
done
