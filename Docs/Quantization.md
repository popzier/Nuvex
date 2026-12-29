# 在 Mac 上量化 GGUF

**已有量化好的 GGUF，直接导入 App 即可。** 这里的脚本只处理本地文件，不下载权重。它使用 llama.cpp 生成单个 GGUF，适用于文本聊天。量化过程在 Mac 上完成，导入后由 iOS 设备推理。

## 先看磁盘和内存

Qwen4-35B-A3B 的 3B 指每步激活的参数量。加上约 20B 参数的 PLE 查找表等，整套权重约有 56B 参数。[原始权重索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors.index.json)记录的大小约为 113.6 GB。从 HF 目录转换时，还需要同时存放 16 位中间文件和量化结果。**如果 Mac 没有足够的可用空间，请直接使用现成的量化文件，或把输出放在有足够空间的其他磁盘上。**

作为参考，[ggml-org 发布的 GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) 中 Q4_K_M 约 32.9 GB，Q2_K 约 27.9 GB。发布者采用了定制的分层精度和校准方案，脚本使用上游通用预设，输出体积和质量会有差异。iPhone 16 Pro 即使能存下文件，也可能因为可用内存不足而加载失败、被系统终止或频繁从磁盘读取。建议先用小模型验证导入、对话和生成速度。

## 准备工具

在项目根目录执行。已有 [llama.cpp b13721](https://github.com/ggml-org/llama.cpp/releases/tag/b13721) 的 Mac 版可将 `LLAMA_QUANTIZE` 设为 `llama-quantize` 的完整路径，或把它放入 `PATH`。也可以安装 CMake 和 Xcode 命令行工具后从源码构建。

```bash
export LLAMA_CPP="$HOME/llama.cpp-b13721"
git clone --depth 1 --branch b13721 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP"
cmake -S "$LLAMA_CPP" -B "$LLAMA_CPP/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_CPP/build" --target llama-quantize --config Release -j 4
```

## 量化现有浮点 GGUF

输入可用 F16、BF16 或 F32。将路径替换为实际文件，输出目录必须已存在。默认使用 Q4_K_M，可改用 Q3_K_S 或 Q2_K 来减小文件体积，代价是可能损失更多精度。

```bash
Scripts/quantize.sh "$HOME/Models/model-bf16.gguf" "$HOME/Models/model-Q4_K_M.gguf"
```

## 从本地 Hugging Face 目录转换并量化

需要上述源码和完整的本地模型目录，包括配置、分词器和所有权重分片。初次安装 [Python 依赖](https://github.com/ggml-org/llama.cpp/blob/b13721/requirements/requirements-convert_hf_to_gguf.txt) 需要联网。以后只需设置 `LLAMA_CPP` 并激活同一个虚拟环境。

```bash
python3 -m venv "$LLAMA_CPP/.venv"
source "$LLAMA_CPP/.venv/bin/activate"
python3 -m pip install -r "$LLAMA_CPP/requirements/requirements-convert_hf_to_gguf.txt"
Scripts/quantize.sh "$HOME/Models/model-hf" "$HOME/Models/model-Q3_K_S.gguf" Q3_K_S
```

对于 [Qwen4 MoE](https://github.com/ggml-org/llama.cpp/blob/b13721/conversion/qwen4exp.py)，脚本保留 PLE 表，跳过 MTP 预测头和视觉编码器。它在输出目录下创建临时目录，正常结束或出错退出后清理。脚本拒绝覆盖已有文件，也不会启用 [二次量化选项](https://github.com/ggml-org/llama.cpp/blob/b13721/tools/quantize/README.md)。完成后将新生成的 `.gguf` 传到设备并在 App 内导入。
