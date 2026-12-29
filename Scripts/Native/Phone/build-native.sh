set -euo pipefail
src=$PWD/.build/phone-mtp/source
out=$PWD/.build/phone-mtp/native
inc="-I$PWD/Scripts/Native/Depth -I$PWD/Scripts/Native/Team -I$PWD/Scripts/Native/Fold -I$PWD/Scripts/Native/Paging -I$PWD/Scripts/Native/Expand -I$PWD/Scripts/Native/Linear -I$PWD/Tests"
flags="-include $PWD/Tests/WorkerStop.h -DQWEN_IOS_FAST -DQWEN_EXTENDED_PAIR -DQWEN_FOLD -DQWEN_PAGING_DEFAULT=\\\"off\\\" $inc -ffile-prefix-map='$PWD'=/build/nuvex -fdebug-prefix-map='$PWD'=/build/nuvex"
cmake -S "$src" -B "$out" -G 'Unix Makefiles' -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT="$(xcrun --sdk iphoneos --show-sdk-path)" -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16+i8mm -DGGML_OPENMP=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_ACCELERATE=ON -DGGML_BLAS=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_MTMD=OFF "-DCMAKE_C_FLAGS=$flags" "-DCMAKE_CXX_FLAGS=$flags"
cmake --build "$out" --parallel 8 --target llama
xcrun --sdk iphoneos clang++ -arch arm64 -miphoneos-version-min=17.0 -O3 -std=c++17 -DQWEN_IOS_FAST "-ffile-prefix-map=$PWD=/build/nuvex" "-fdebug-prefix-map=$PWD=/build/nuvex" -I Vendor/include -c Scripts/Native/Sampling.cpp -o "$out/Sampling.o"
xcrun --sdk iphoneos clang -arch arm64 -miphoneos-version-min=17.0 -O3 "-ffile-prefix-map=$PWD=/build/nuvex" "-fdebug-prefix-map=$PWD=/build/nuvex" -I Tests -c Scripts/Native/Fold/WorkerStop.c -o "$out/WorkerStop.o"
xcrun libtool -static -o .build/phone-mtp/libllama.a "$out/src/libllama.a" "$out/ggml/src/libggml.a" "$out/ggml/src/libggml-base.a" "$out/ggml/src/libggml-cpu.a" "$out/ggml/src/ggml-metal/libggml-metal.a" "$out/Sampling.o" "$out/WorkerStop.o"
