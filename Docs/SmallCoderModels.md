# iPhone 16 Pro 小型编程模型筛选

后续已完成 [1.5B 手机实测](Measurements/Coder15.md)及[四个新候选的 Mac 筛选](Measurements/CoderLocalScreen.md)。下文保留最初调研，不代表最新实测状态。

2026-12-27。目标为本地单会话连续解码超过 50 token/s，并能通过实际代码测试。此次只研究资料，没有下载模型、切换手机模型或更改 App。

首选候选为 **Qwen2.5-Coder-1.5B-Instruct 4-bit**。代码专项训练和较小的权重规模更贴合当前需求，但尚不能把它在现有 App 上超过 50 token/s 视为已验证。

| 候选 | 公开速度证据 | 本次判断 |
| --- | --- | --- |
| Qwen2.5-Coder-1.5B-Instruct，MLX 4-bit | Lapis 作者报告 A18 Pro 84.2 token/s，未找到同等完整的原始计时日志 | 代码优先的首测候选，速度证据仍需复核 |
| Qwen3.5-0.8B，MLX 4-bit | vllm-ios 作者报告 iPhone 16 Pro 单路 103 token/s，提供原始 JSON；Pocket AI Lab 在不同的 iPhone Air/A19 上报告 GGUF Q4_K_M 73.7 token/s | 有明确的速度候选证据，编程能力尚未验收 |
| Qwen2.5-Coder-3B，MLX 4-bit | Lapis 作者报告 A18 Pro 39.8 token/s | 当前证据不满足 50 的硬门槛 |
| Qwen3.5-2B，Q4_K_M | Pocket AI Lab 在 iPhone Air/A19 上报告 36.6 token/s | 不能以该证据判定满足 iPhone 16 Pro 上的 50 门槛 |

Qwen2.5-Coder-1.5B 的官方 GGUF 文件中，Q4_K_M 约 1.12 GB，Q4_0 约 1.07 GB。GGUF 与 MLX 是不同的打包和后端路径。不能把 MLX 报告的 84.2 直接当作现有 llama.cpp 应用的性能。

现有 App 的导入检查已接受 qwen2 架构，Qwen2.5-Coder 可优先沿用 GGUF/Metal。Qwen3.5 还需补充导入架构和模板支持。这里只核查了本地代码，没有修改实现。

建议的编程验收范围为短函数、脚本和小型组件，至少包括 Python 区间合并、JSON 数据转换、Swift 环形缓冲区。必须执行生成代码的单元测试，同时统计可见代码输出的解码速度、首词时间及连续三轮的热状态。高生成速度本身不代表代码正确。

本轮没有确认任何模型在本 App 与本机上同时通过两个要求，推荐结果属于有依据的候选排序。

来源如下。

- [Qwen 官方 Coder 1.5B 模型卡](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)
- [官方 GGUF 文件及大小](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/tree/main)
- [Lapis 作者的代码模型速度表](https://lapis.lvrpiz.com/en/blog/offline-ai-code-assistant)
- [vllm-ios 的单路与多路说明](https://github.com/jonready/vllm-ios#measured-on-an-iphone-16-pro)
- [vllm-ios 原始结果](https://raw.githubusercontent.com/jonready/vllm-ios/main/docs/benchmark_results_20260825.json)
- [Pocket AI Lab 的 Qwen3.5-0.8B 实测](https://ananasdda.github.io/pocket-ai-lab/models/unsloth/qwen3-5-0-8b-gguf/)
- [Pocket AI Lab 的 Qwen3.5-2B 实测](https://ananasdda.github.io/pocket-ai-lab/models/unsloth/qwen3-5-2b-gguf/)
- [同档通用 Qwen 1.5B 在 iPhone 16 Pro 上的持续负载研究](https://consciousengines.com/research/llm-inference-at-the-edge)
