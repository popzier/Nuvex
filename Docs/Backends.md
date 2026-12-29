# iPhone 16 Pro 上的 Qwen4-35B-A3B 推理方案

截至 2026-12-26，公开资料中没有发现 iPhone 16 Pro 本地、单会话、连续生成 **200 token/s** 的可复现实测。这个目标要求平均每 **5 ms** 交付一个新 token。最值得复测的方案是保留当前 GGUF 做对照，再测试 Metal 稠密层和按需加载专家。若能换权重格式，TensorFold 有同代 iPhone 的专门实现。

## 怎样看手机上的速度数据

下表来自项目作者的报告。机型、模型量化、缓存、温度和测试长度不同，不能直接拿来预测本 App 的速度。

| 实现和设备 | 单会话输出 | 测试条件与限制 |
| --- | ---: | --- |
| Atomic Chat，iPhone 16 Pro，8 GB | 4.2 token/s | AD-IQ2_XS，24.23 GB，按需读取专家和 PLE 表。首个 token 等待 8–14 秒。作者只试了两个短提示，未测持续发热。[开发者原帖](https://www.reddit.com/r/Qwen_AI/comments/1yfyc89/we_ran_qwen_4_35ba3b_on_iphone_16_pro/) |
| TensorFold，iPhone 16 Pro Max，8 GB，Fast | 11.11、11.12 和 11.62 token/s | 强制生成 400 token。前两次专家缓存为 2560 MB，第三次为 3008 MB。**229.4 token/s 是处理输入提示词的速度**，用到了 Core ML 和 Neural Engine。[引擎配置和测量表](https://github.com/ThinkOffApp/TensorFold/blob/015447abb6b42da6673aaf75f6d85aed617039b6/docs/ios-phone.md#L84-L101) |
| TensorFold，iPhone 16 Pro Max，Exact | 6.0–6.1 token/s 短答，4.2–5.8 token/s 长对话 | 使用 1536 MB 专家缓存。作者另报 Fast 模式 13.9 token/s，未按上行的 400 token 协议披露该次成绩。[旧版实测](https://github.com/ThinkOffApp/tensorfold-iphone/tree/2be299bd992a73ea65d114eeaf6cf147e59f0144#measured-numbers) · [项目方公告](https://www.thinkoff.io/) |
| TensorFold Metal 4 分支，iPhone 17 Pro Max | 12.7 token/s | 27 个输入、442 个输出，EXL3 2.5 bpw 变体。硬件与权重都不同。[作者实验](https://github.com/cantkow/tensorfold-qwen4-ios/tree/bb0ecb18670c24acce1f1e6ccd6d89074ceebcd9) |
| TensorFold Vulkan，Galaxy S26 Ultra | 平均 9.4 token/s | 0.4.0 版长提示六次测试，单次为 8.12–11.08 token/s。Android 设备只用于对照专家调度策略。[测试表](https://github.com/ThinkOffApp/tensorfold-android/blob/9e1cd357cbc24360e7ad801ff4f0fc20c809e10d/README.md#L161-L189) |

## 现有量化的权重开销

[模型配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)显示主干有 40 层，每层从 256 个专家中选择 8 个。按[下载清单](../Core/Resources/Weights.json)锁定的 [Unsloth 主分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_S)实读 GGUF 目录，本版本是混合量化。120 个主干专家张量中，IQ1_S 与 IQ2_XXS 各 48 个，IQ1_M 有 16 个，IQ2_XS 有 8 个。

| 主分片组成 | 存储字节 | 单步解码的估算方式 |
| --- | ---: | --- |
| 路由专家 | 7,398,752,256 | 选中 8/256，约 231,211,008 字节 |
| 输出投影 | 286,064,640 | 计算完整词表 logits 时读一遍 |
| 其余主干张量 | 1,283,396,096 | 估算时按每步读一遍 |
| 输入词嵌入 | 286,064,640 | 按行读取，略去 |
| 可选 MTP 层 | 486,792,192 | 普通单步解码不启用 |

计算方法是按偏移排序主片中的 911 个张量，以相邻偏移差估算占用。最后一个张量算到文件末尾。主片数据区从字节 11,006,560 开始，层 40 归入 MTP，层 0–39 名称含 `_exps.` 的张量归入路由专家。[第二片的 PLE 表](https://huggingface.co/qmint-ai/Qwen4-35B-A3B-GGUF)按行查找，无需将整表计入每步读取量。

普通单步解码若逐次读取上述权重，约为 **1.80 GB/token**，200 token/s 对应约 **360 GB/s** 的逻辑读取量。若路由专家恰有 90% 的字节命中内存缓存，剩余 10% 在这个目标下仍需从存储取约 4.62 GB/s。两项都是估算。缓存复用、投机验证、额外搬运和实际命中率都会改变物理流量，因此不能从这里推出手机的绝对速度上限。

## 引擎选择

| 路线 | 可用代码及迁移成本 |
| --- | --- |
| llama.cpp | [b13721 的 Qwen4 实现](https://github.com/ggml-org/llama.cpp/blob/b13721/src/models/qwen4exp.cpp)直接兼容现有 GGUF。优先测试当前设备上的 CPU 基线和 Metal 混合方案。用[上游专家放置规则](https://github.com/ggml-org/llama.cpp/blob/b13721/common/common.h#L1346-L1357)保留路由专家在 CPU 端，强制 PLE 按需读取。跨 CPU/GPU 同步也会耗时，须测量再决定。 |
| MobiInfer Android | [IPADS 实测与分档](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/5b8b26ae3b62c9efbb2f4defe4a1382a17a2d1c1/README.md#性能数据)采用 Hexagon NPU 专用权重、提前预测专家和 DFlash2。保留 iOS 现有 GGUF，单独测试可迁移的[调度、草稿和内存降档](Measurements/Lookahead.md)。 |
| TensorFold iOS | [引擎源码](https://github.com/ThinkOffApp/TensorFold/tree/015447abb6b42da6673aaf75f6d85aed617039b6)采用 Apache 2.0，[示例 App](https://github.com/ThinkOffApp/tensorfold-iphone#licences)采用 AGPL-3.0。按[构建说明](https://github.com/ThinkOffApp/TensorFold/blob/015447abb6b42da6673aaf75f6d85aed617039b6/docs/ios-phone.md#L127-L138)先生成适配 iOS 的 Zig 标准库副本，再构建 `libtfqwen4.a`，通过 [C 接口](https://github.com/ThinkOffApp/TensorFold/blob/015447abb6b42da6673aaf75f6d85aed617039b6/tools/ios/tfqwen4.h)接入现有 UI。需换约 46.9 GB 的 RadixArk NVFP4，Fast 模式另需约 9 GB 辅助文件，示例 App 要求 iOS 26。Fast 会重新量化常驻权重和专家，须单测质量。 |
| Atomic Chat / Atomic Engine | [Atomic Engine](https://github.com/AtomicBot-ai/atomic-engine)公开了 MIT 许可的桌面 Metal、CUDA 代码，包含 [Qwen4 专家缓存与 MTP](https://github.com/AtomicBot-ai/atomic-engine/blob/main/docs/QWEN4_POLY.md)。未确认上述 iPhone App 的同版引擎或 iOS 构建流程开源。可复用设计思路，不能据此承诺有现成的 iOS 库。 |
| MLX Swift / MLX LM | [MLX Swift LM 注册了 qwen4_moe](https://github.com/ml-explore/mlx-swift-lm/blob/e1862000dc1abe22317b907bf56ca84e1d23ee01/Libraries/MLXLLM/LLMModelFactory.swift#L108-L110)，也有 [MTP 草稿模型](https://github.com/ml-explore/mlx-swift-lm/blob/e1862000dc1abe22317b907bf56ca84e1d23ee01/Libraries/MLXLLM/Models/Qwen4ExpMTP.swift)。官方列出的 [4-bit 文本权重](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/main)约 31.26 GB，需另做低内存验证。Python 版 [mlx-lm](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/qwen4_exp)有 qwen4_exp 实现，核查时 [qwen4_moe 适配 PR](https://github.com/ml-explore/mlx-lm/pull/2140)仍处于打开状态。 |
| MLC LLM | [上游模型注册表](https://github.com/mlc-ai/mlc-llm/blob/f84d991c7da97a210af740e670f451b01662f5e1/python/mlc_llm/model/model.py)中未找到 qwen4_moe。选择此路线需补齐模型实现、转换与端上验证。 |
| Swiftlet / Flash-MoE | [Swiftlet](https://github.com/leonickson1/Swiftlet/tree/60f9e2bf7ee0bac80e244f86cb589ef51320e6ee)为 Apache 2.0 的 Swift + Metal 引擎，需要约 29 GB 的 Qwen4 qpack。其 19 token/s 来自 M5 Pro Mac。[Flash-MoE 原项目](https://github.com/danveloper/flash-moe)测的是 Mac 上的 Qwen3.5-397B，适合参考 I/O 和 Metal 流水线。 |

## 真机验证顺序

1. 同一套 GGUF、相同提示和贪心采样，对比 CPU、Metal 稠密层加 CPU 专家。分别记录模型加载时间、首 token 延迟、输入预填充和持续解码速度。让首个输出 token 时间为 t₁，末个为 tₙ，解码速度用 `(N - 1) / (tₙ - t₁)`，仅统计模型确认的输出。
2. 用短问答、中文长文和代码三种请求，每种至少测三次。另做 400 token 基准并连续运行五分钟，记录热状态、峰值内存和速度变化。提前遇到结束符时报告实际长度，强制长度测试独立标记。
3. 若缺页占用主要耗时，优先做容量受限的专家缓存、异步预取和邻近读取合并。记录每步读盘字节与命中率，避免预取无用专家。Apple 的 [LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language)说明了减少读取量与合并读取的思路。
4. 最后单独测试单步 MTP。每次主模型前向最多确认两个 token，即使候选全命中，也只能将前向次数大致减半。主模型必须验证候选，拒绝时回滚递归状态和 KV 缓存。先核对贪心输出逐 token 一致，再报告候选接受率和端到端收益。只给输入预填充加速，或把多个并发会话吞吐相加，都不能证明单会话达到了目标。
