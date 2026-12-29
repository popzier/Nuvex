# Qwen 小型编程模型 Mac 本地筛选

2026-12-27。按用户最新要求改为本地筛选，本轮没有向手机安装新模型或 App，也没有更改手机推理设置。**所有本报告速度均来自 Apple M2 Pro Mac，不能当作 iPhone 的 token/s。**

本次表现最好的候选为 **Qwen2.5-Coder-3B-Instruct Q4_K_M**：每轮 3/5 完整通过，高于 1.5B 基准的 1/5；三轮加权输出 **60.48 token/s**，文件约 2.10 GB。它仍有 Swift 编译错误，不能认定能可靠完成一般编程任务。**手机超过 50 token/s 尚未验证。**

## 环境与方法

MacBook Pro，Apple M2 Pro，12 核 CPU、32 GB 内存，macOS 26.7.1。使用本地 llama.cpp b13721 macOS framework，直接编译 App 共用的 `Engine.swift`、模型检查与分词模板代码。没有运行模拟器，没有 Agent 工具调用，也没有推理服务或云端回退。

Metal，4 CPU 线程，2048 上下文，最多回复 768 token，温度 0，不启用 MTP。Qwen3/3.5 使用官方模板的关闭思考前缀 `<think>\n\n</think>\n\n`；Qwen2.5 沿用标准 ChatML。温度 0 用于与既有基准保持一致，不代表各模型官方建议的最佳采样配置。

每个模型测三轮。每轮先做 `2+3=5` 控制题，再按原来的五道题生成代码：Python 合并区间、LRU、高频整数排序，Swift 泛型缓冲区、返回首次命中位置的二分查找。题目和独立测试没有随候选改变。轮内复用模型，每题空历史，轮间卸载重载；系统文件缓存没有清空。

原始生成代码提取后不修复、不补导入，在 Mac 执行 Python 测试及 Swift 编译/执行。LRU 同时人工检查常数时间的数据结构，二分查找检查对数时间。缓冲区题没有指定 O(1)，功能测试通过不等于实现了高效的环形存储。

## 已完成候选

| 模型 | 量化 | 文件 GB | 三轮加权输出 token/s | 每轮完整通过的不同题数 |
| --- | --- | ---: | ---: | ---: |
| Qwen2.5-Coder-1.5B-Instruct 基准 | Q4_K_M | 1.117 | 108.94 | 1/5 |
| Qwen3.5-0.8B | Q4_K_M | 0.533 | 157.19 | 1/5 |
| Qwen3.5-2B | Q4_K_M | 1.281 | 86.87 | 2/5 |
| Qwen3-1.7B | IQ4_XS | 1.010 | 107.94 | 2/5 |
| **Qwen2.5-Coder-3B-Instruct** | **Q4_K_M** | **2.105** | **60.48** | **3/5** |

输出速度为五道代码题全部 `output - 1` 间隔之和除以全部 `decodeSeconds`。排除单 token 控制题，不计预填充和首 token。三轮均为确定性生成，相同模型的三轮源码一致，因此是五道不同题的复测，不是十五道不同题。

不同系列的分词器不同，token/s 不代表完全相同的代码字数/秒。

| 模型 | 第 1 / 2 / 3 轮输出 token/s | 五题输出 token 数 | 代码题首 token 中位秒 |
| --- | --- | --- | ---: |
| Coder 1.5B | 106.36 / 109.64 / 110.91 | 94 / 116 / 120 / 193 / 111 | 0.125 |
| Qwen3.5-0.8B | 155.25 / 159.44 / 156.95 | 135 / 151 / 104 / 230 / 159 | 0.078 |
| Qwen3.5-2B | 88.31 / 81.97 / 90.82 | 165 / 156 / 99 / 333 / 260 | 0.126 |
| Qwen3-1.7B | 108.91 / 106.21 / 108.75 | 98 / 123 / 72 / 140 / 109 | 0.148 |
| Coder 3B | 58.74 / 65.92 / 57.44 | 122 / 132 / 114 / 172 / 163 | 0.211 |

以上均自然结束，没有达到回复上限，记录的系统热状态均为 nominal。短代码复测不能证明长期持续负载性能；后台应用没有严格隔离。

## 失败与取舍

- 基准只通过高频整数排序，与[上一轮手机生成结果](Coder15.md)一致。
- Qwen3.5-0.8B 同样只通过词频题。合并区间会修改输入，LRU 未正确覆盖旧值，Swift 缓冲区及二分代码不能编译。速度更高，代码能力没有在这组题上提高。
- Qwen3.5-2B 通过 LRU（每轮 813 项断言）和词频（210 项）。合并区间仍原地排序，Swift 缓冲区调用无约束的 `Element()`，二分代码缺少函数参数标签，均失败。
- Qwen3-1.7B 通过词频（210 项）和缓冲区功能（2029 项）。缓冲区通过 `Array.removeFirst()` 实现，操作是 O(n)。合并区间既修改输入又漏掉端点相接，LRU 淘汰顺序错误，二分没有返回首次位置。
- Coder 3B 通过 LRU（813 项）、词频（210 项）及二分（5880 项），每轮共 6903 项通过断言。合并区间仍修改输入；Swift 缓冲区调用无约束的 `Element()`，未提供可访问的 count，无法编译。

0.8B 更快但未提升正确率；1.7B 和 2B 各只多通过一题；3B 的提升最大，代价是约两倍文件空间、比基准低约 44% 的 Mac 输出速度。更大规模没有解决全部要求，不把这些候选标为已满足用户全部目标。

五道短题只用于本次需求筛选，不能推导全面编程能力排名。现有手机基准为 46.45 token/s，而同一模型在本 Mac 为 108.94，已经说明 Mac 超过 50 不代表手机达标；也不能把两者速度比例套到不同架构。

## 原始记录与来源

[完整记录目录](coder-screen-mac/)按模型保存三轮 JSON、Metal 日志、生成源码和独立执行的 `quality.json`。所有新下载文件均按发布方 SHA-256 校验通过，固定 revision、文件大小和哈希保存在同目录的模型元数据中。模型配置也写入 App 目录，为后续接入保留，当前未部署到手机。

Python 答案在独立模块命名空间执行，参考测试的 `Counter`、`OrderedDict` 等导入不会替答案补依赖；Swift 答案与测试入口分文件编译。检查器新增回归测试，确认缺少导入必须失败、完整正确答案通过。

3B 文件来自官方 GGUF 仓库，revision `f74adce6aa16316c625447af059dbebe4983757c`，SHA-256 为 `724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7`。其 `general.name` 含 AWQ 字样，但 GGUF 的 file_type 为 15，加载日志确认为 Q4_K - Medium；本次运行的是此固定哈希 GGUF 的 Q4_K_M 推理，不据名称推断转换来源。3B 日志确认 37/37 层在 GPU，其余模型为 25/25 或 29/29。

- [Qwen3.5-0.8B 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B)及 [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF)。
- [Qwen3.5-2B 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-2B)及 [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF)。
- [Qwen3-1.7B 官方模型卡](https://huggingface.co/Qwen/Qwen3-1.7B)及 [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF)。
- [Qwen2.5-Coder-3B 官方 GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/tree/f74adce6aa16316c625447af059dbebe4983757c)。

## 复测

```bash
# 只在 Mac 执行，复用本地已准备好的 macOS llama.framework。
Scripts/benchmark-coder-mac.sh Models/Qwen3-1.7B-IQ4_XS.gguf .build/qwen35/mac-qwen317 3
# 检查生成源码后再运行。此脚本不修复生成的答案。
python3 -B Tests/ReportCoder15.py .build/qwen35/mac-qwen317/round[123].json --output .build/qwen35/quality-qwen317
# 本次表现最好的候选
Scripts/benchmark-coder-mac.sh Models/qwen2.5-coder-3b-instruct-q4_k_m.gguf .build/qwen35/mac-coder3 3
python3 -B Tests/ReportCoder15.py .build/qwen35/mac-coder3/round[123].json --output .build/qwen35/quality-coder3
```

iOS Release 编译与 103 项 Python 测试通过；GGUF 结构检查测试通过。没有修改原生计算内核。
