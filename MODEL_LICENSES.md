# Nuvex 模型许可声明

Nuvex 的 [MIT 许可](LICENSE)仅覆盖自有代码。iOS 和 macOS 安装包不含模型权重。iPhone 在用户确认后从上游下载 GGUF，Mac 使用用户选择的本地文件。以下清单仅适用于 [iPhone 下载目录](Core/Resources/Weights.json) 指定的文件，不能据此推断同名导入文件、其他量化版本或云端服务的许可。

- 本页列出的原始模型由 Qwen 发布，量化文件由各条目注明的发布者提供。名称仅用于标明来源，不代表官方合作或背书。
- 许可正文见 [Apache License 2.0](Core/Resources/Apache-2.0.txt)。如需再分发，请核对上游第 4 条的要求，提供许可副本，保留适用的版权和署名声明，标明修改，并按要求传递上游 NOTICE 中适用的声明。
- 导入或共享其他模型前，请核对该文件及其基础模型的许可是否适用于你的用途。下载平台的服务条款单独适用。

iPhone 可从「设置 → 开源许可与模型声明」离线查看。Mac 可从菜单栏面板底部的「更多操作」打开。新增或更换下载来源时，请按[贡献指南](CONTRIBUTING.md)复核许可并同步本页。

<!-- reviewed-models -->
## [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

**IQ1_S + Q1_0** · [Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)

组合使用 Unsloth 的 IQ1_S 主权重和 QMint AI 的 Q1_0 查找表。两个分片分别下载，文件在本地重命名。

- [Unsloth](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) · [模型卡 294ca79b](https://modelscope.cn/api/v1/models/unsloth/Qwen4-35B-A3B-GGUF/repo?Revision=294ca79bf6aa31757eff9dd25b8598100f86d8a9&FilePath=README.md) · Apache-2.0
  - 上游文件 `UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`
  - SHA-256 `4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee`
- [QMint AI](https://huggingface.co/qmint-ai/Qwen4-35B-A3B-GGUF) · [模型卡 7acd7297](https://huggingface.co/qmint-ai/Qwen4-35B-A3B-GGUF/blob/7acd7297d85b72626b40b06462dd290f5ade15d2/README.md) · Apache-2.0
  - 上游文件 `QM-IQ3_S-1bitPLE/Qwen4-35B-A3B-QM-IQ3_S-1bitPLE-00002-of-00002.gguf`
  - SHA-256 `7a6c7e6af0144161432a4b368edf4d366f5991f8ed586af75895af66e928f17e`

## [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)

**Q4_K_M** · [Apache-2.0](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/LICENSE)

Unsloth 将原模型转换为 GGUF 格式并以 Q4_K_M 量化。

- [Unsloth](https://modelscope.cn/models/unsloth/Qwen3.5-0.8B-GGUF) · [模型卡 88467eb7](https://modelscope.cn/api/v1/models/unsloth/Qwen3.5-0.8B-GGUF/repo?Revision=88467eb7c8e3b6e7894c794f373050d4dbc6ae8a&FilePath=README.md) · Apache-2.0
  - 上游文件 `Qwen3.5-0.8B-Q4_K_M.gguf`
  - SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`

## [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)

**Q4_K_M** · [Apache-2.0](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/LICENSE)

Unsloth 将原模型转换为 GGUF 格式并以 Q4_K_M 量化。

- [Unsloth](https://modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF) · [模型卡 90057e31](https://modelscope.cn/api/v1/models/unsloth/Qwen3.5-2B-GGUF/repo?Revision=90057e31161eb95cc0bc1413c4f53b44de9b49c8&FilePath=README.md) · Apache-2.0
  - 上游文件 `Qwen3.5-2B-Q4_K_M.gguf`
  - SHA-256 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`
