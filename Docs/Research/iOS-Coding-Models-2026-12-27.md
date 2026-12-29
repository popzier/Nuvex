# iPhone / iPad 本地编程 Agent 模型调研

调研日期：2026-12-27。目标是模型在设备上推理，能够调用工具、读取和修改项目。本文没有重新下载权重或运行新模型；真机数据来自明确标注的公开来源及本工程已有记录。

## 选型建议

第一轮建议测 **Nanbeige4.3-3B、Spark-X2.6-4B、Qwen3.5-4B**，保留现有 Qwen4 作为对照。前两者具有更直接的编程 Agent 评测证据；Qwen3.5-4B 有较完整的 Apple 部署路径和离线编程应用案例。这是候选优先级，不是经过同一台 iPhone 实测的能力排名。

| 候选 | 所选部署文件大小 | 编程 / Agent 公开证据 | iOS 部署证据与判断 |
| --- | ---: | --- | --- |
| **Nanbeige4.3-3B** | 官方 Q4_K_M：2.60 GiB，约 2.79 GB；Q6_K：约 3.72 GB | 团队报告 SWE-bench Pro 67.85、Terminal-Bench 2.1 68.57，支持工具调用和非思考模式 | 官方提供 GGUF，需要支持 `nanbeige` 架构的新版引擎。优先验证真实项目成功率、循环层计算和缓存成本。[模型卡](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)、[官方量化](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) |
| **Spark-X2.6-4B** | 官方 Q4_K_M：约 3.54 GB | 官方报告 SWE-bench Verified 62.8、Pro 54.3、BFCL v4 71.8 | 已有 iPhone / iPad 应用集成；适合作为首轮主力候选。[模型卡](https://huggingface.co/XHToken/Spark-X2.6-4B)、[官方量化](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF)、[移动应用证据](https://github.com/XHToken/Spark-X2.6/wiki/Mobile-Apps) |
| **Qwen3.5-4B** | ggml-org Q4_K_M：约 3.03 GB | 官方 LiveCodeBench v6 55.8、BFCL v4 50.3；支持工具调用 | 适合做现有项目的基础对照。Pad Code AI 开发者明确将其用于离线 Plan / Edit / Auto。[模型卡](https://huggingface.co/Qwen/Qwen3.5-4B)、[量化文件](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF)、[应用开发者说明](https://phamhungtien.com/guides/offline-ai-coding-on-ipad/) |
| **Gemma 4 E2B / E4B** | LiteRT-LM 包：约 2.58 / 3.65 GB | 具备工具调用；仍需测项目修改能力 | Google 官方有 iPhone 17 Pro GPU 测速：E2B 约 56–57、E4B 25 token/s，适合作为移动性能对照。[官方设备数据](https://developers.google.com/edge/litert-lm/overview) |
| **Qwen3.5-9B** | 例如 Vultr Q4_K_M：约 6.13 GB | 官方 LiveCodeBench v6 65.6、BFCL v4 66.1 | 可放入高内存 iPad 的第二轮测试，不能仅凭内存容量保证稳定运行。[模型卡](https://huggingface.co/Qwen/Qwen3.5-9B)、[所选量化](https://huggingface.co/vultr/Qwen3.5-9B-GGUF) |

表中数字分别来自发行方，测试框架、推理预算和任务集可能不同，不构成统一排行榜。SWE-bench Pro、Verified、Terminal-Bench、LiveCodeBench、BFCL 也不能相互换算。算法题和函数调用得分均不能直接代表多轮改项目的成功率。

文件大小是对应发布包的存储量，不是运行内存；不同格式可能包含不同精度的 embedding 或其他组件。尤其不能把 Q4 简化为“全部参数都恰好 4 bit”。上述小模型的完整手机量化 Agent 成绩仍需本地验证。

## 三个需要特别注意的候选

**Spark-X2.6-4B 属于科大讯飞的星火系列。** 官方平台记录其于 2026-10-21 上线，Hugging Face 发布账号为 XHToken。它是面向端侧的模型，支持不同推理强度。[讯飞官方介绍](https://maas.xfyun.cn/document/guide/2%E3%80%81%E6%A8%A1%E5%9E%8B%E4%BB%8B%E7%BB%8D/2.1.1%20Spark-X2.6.html)

Spark 的移动应用列表区分了商店版本、开发者演示和模型配置，未独立安装验证。它能证明已有集成路径，不能证明手机上的 Agent 成功率、持续吞吐或功耗。官方代码成绩使用 thinking；短输出预算下需检查是否只生成了思考而没有完成补丁。[移动应用列表及证据边界](https://github.com/XHToken/Spark-X2.6/wiki/Mobile-Apps)、[推理预算说明](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF/blob/main/THINKING-BUDGET.md)

**Nanbeige 的 3B 是非 embedding 参数口径。** 不能按名称当作完整 3B 模型。它有 22 个共享权重层、循环两次；llama.cpp 将其展开为 44 个逻辑层，各自保存 KV。按配置估算，FP16 KV 每 token 约 176 KiB，8,192 token 约 1.375 GiB，16,384 token 约 2.75 GiB；这仅是缓存张量估算，还没有加权重、计算缓冲和界面开销。官方量化卡提供经过量化训练的 GGUF，优先测试该版本。[配置](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/main/config.json)、[引擎实现](https://github.com/ggml-org/llama.cpp/blob/master/src/models/nanbeige.cpp)、[官方量化卡](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)

目前找到的 Nanbeige iPhone 16e 社区 LiteRT 转换报告约 5.38 token/s，但仅有 1,024 总上下文，属于用户报告的短生成测试，不能据此认定已满足编程 Agent。作者也记录了一道量化后答错的算术题。[转换作者的报告](https://huggingface.co/ppabis/Nanbeige4.3-3B-LiteRT-LM)

**Gemma 的高手机吞吐值得参考，但不能直接当作代码能力领先。** Google 概览中 E2B 的两处解码数据分别为 56 和 57，模型卡给出 56.5，因此采用约数。官方测试为 1,024 输入、256 输出、2,048 上下文，缓存已初始化，首词延迟不含模型加载；不能当作 8K 编程 Agent 的速度。概览中的 Peak CPU Memory 也不是模型总内存，不能据此声称模型只占几百 MB。[Google 官方性能与支持表](https://developers.google.com/edge/litert-lm/overview)、[E2B 测试口径](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm)、[E4B 测试口径](https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm)

## 现有 Qwen4 路线

Qwen4-35B-A3B 官方参数口径是 35B 主模型、3B 激活，另外还有约 20B n-gram embedding 和 2B MTP。A3B 不代表只需保存 3B 参数。当前查到的开放权重 Qwen4 是这个规格，未查到官方 4B / 9B Qwen4。[官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[官方仓库](https://github.com/QwenLM/Qwen4)

本工程使用 12.63 GB 的 IQ1_S 主片加 Q1 PLE，与常规 Q4 部署不同。已有 iPhone 16 Pro 测试证明可本地生成，但没有评估这套量化的项目修改成功率。12 月 27 日热状态 serious 下，关闭 MTP 的两轮长答合并约 6.67 token/s；MTP 三候选为 6.78，波动不足以证明稳定加速。测试上下文为 1,024，长答问题的模板输入只有 37 / 130 token，不能外推为几千 token 工具上下文的表现。[本工程真机记录](../Measurements/PhoneMTP.md)

因此保留 Qwen4 作为现有对照即可，下一轮更值得测小模型在多轮任务中的成功率和耗时。举例说，在稳定 6.67 token/s 的假设下，仅生成 2,000 token 就约需 5 分钟；这只是算术估算，还未包括预填充、工具执行或重试。

## 在当前工程落地

建议继续用已有 **llama.cpp**，完成模型模板、工具调用解析、工具执行和结果回填。llama.cpp 的工具调用文档描述了模型专属和通用格式；现有 C API 能输出文字，并不意味着应用已经实现这些步骤。[官方工具调用文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)

MLX Swift LM 可作为第二个后端，具有 iOS 示例及工具调用支持。Spark 的 Python MLX 工程不能直接视为已支持 Swift；每种新模型都要核对具体后端的架构支持。[MLX Swift 工具调用](https://github.com/ml-explore/mlx-swift-lm/blob/main/skills/mlx-swift-lm/references/tool-calling.md)、[模型支持表](https://github.com/ml-explore/mlx-swift-lm/blob/main/skills/mlx-swift-lm/references/supported-models.md)

LiteRT-LM 对 Gemma 有明确手机性能证据，但 Swift API 当前仍为 Early Preview；官方支持表显示 iOS 可用 CPU / GPU，没有 iOS NPU 后端。[Google 官方支持表](https://developers.google.com/edge/litert-lm/overview)

本工程当前 `ModelFiles.swift` 只接受 `qwen4exp` 和 `qwen2`；README 也明确尚未接工具调用。新增候选需要核对原生引擎支持、放开相应架构、接入各自模板与解析器，不能只下载文件后切换名称。[模型导入代码](../../Core/Apple/ModelFiles.swift)、[工程说明](../../README.md)

建议先提供 `list_files`、`read_file`、`search`、`apply_patch` 四个本地工具，再接 `run_tests`。iOS 可以通过用户选择的目录获得受控读写权限；完整 Xcode、任意 shell 和桌面依赖安装需要另行设计执行环境，或使用 Mac / CI runner。使用远端执行时，模型推理可以仍在本地，但整个流程不再完全离线。[Apple 目录访问](https://developer.apple.com/documentation/uikit/providing-access-to-directories)、[Apple 运行时安全](https://support.apple.com/en-gb/guide/security/sec15bfe098e/web)

## 建议的第一轮评测

- 统一提供同样的工具、项目副本和任务预算；按模型官方模板分别适配。
- 先用 4K 上下文跑通，再测 8K；上下文还必须容纳工具定义、历史、文件片段和输出。
- 使用约 20 个小项目任务：Swift / Python / TypeScript 各覆盖单文件修复、两三文件联动、失败测试后的修复；测试集只是建议，尚未执行。
- 主要记录测试通过率、补丁成功率、无效工具调用与重试次数、整任务耗时。另记首词延迟、输入和输出速度、可用内存、进程峰值和热状态。
- 连续运行足够长时间观察热衰减，分开记录冷启动和复用上下文。不要用模拟器结果代替 iPhone。
- 在相同任务上比较模型原始推荐配置与受限推理预算，避免为了缩短单轮回答而增加整任务重试。

物理 RAM 不等于应用可用内存，机型分档只适合决定测试顺序。应实际测量可用内存；Apple 的提高内存上限 entitlement 也不是所有设备上都保证有效。[Apple 可用内存 API](https://developer.apple.com/documentation/os/os_proc_available_memory)、[内存上限能力说明](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit)

补充候选：LFM3-1.7B 很小且有工具调用，但官方模型卡仍明确不推荐用于 agentic coding，因此不列入首轮编程主力；Qwen3-Coder-30B-A3B 则总权重较大，不按激活参数当作小手机模型。[LFM3 官方卡](https://huggingface.co/LiquidAI/LFM3-1.7B)、[Qwen3-Coder 官方卡](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)
