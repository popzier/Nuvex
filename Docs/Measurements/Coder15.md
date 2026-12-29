# Qwen2.5-Coder-1.5B-Instruct 真机验证

2026-12-27，在 iPhone 16 Pro（iOS 26.7.1）上使用Nuvex App 的 llama.cpp Metal 后端。三轮加权连续输出 **46.45 token/s，未达到 50 token/s**。五道不同编程题中 **1/5** 完全通过，当前配置不足以作为可靠的编程主模型。

## 模型与接入

官方 [Qwen GGUF 仓库](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/tree/f86cb2c1fa58255f8052cc32aeede1b7482d4361)，文件 `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`，Q4_K_M 混合 4-bit 量化，1,117,320,768 bytes（1.12 GB / 1.04 GiB）。下载后 SHA-256 校验通过。

```text
cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046
```

[魔搭官方同名模型](https://www.modelscope.cn/models/qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF)也有此文件。官方文件 API 中 revision `bdc21ef90a38455f2099bbb6f47714d5f242268a` 的大小和 SHA-256 与上述文件完全一致。App 目录当前使用固定 revision 的 Hugging Face 下载地址。已完成的文件直接传入手机，没有重复下载。

模型已加入 App 模型管理。手机保留原有大模型，并已选择 Coder 1.5B、Metal、4 线程、温度 0、2048 上下文、768 回复上限、关闭 MTP。日志确认 **29/29 层 offloaded to GPU**。使用标准 ChatML 文本模板，没有额外草稿模型，也没有使用 Qwen4 的预测层。

## 速度与口径

Debug App 每轮先做 `2+3=5` 控制题，再做五道代码题。每题清空对话，轮内复用模型，轮间重启 App，固定种子 7319。直接测量主模型生成，不含 Agent 工具执行与自动修复循环。三轮确定性提示得到相同代码，是五道不同题的重复测量。

| 轮次 | 五题加权输出 token/s | 五题输入 token/s | footprint 峰值 MiB | 常驻集峰值 MiB |
| --- | ---: | ---: | ---: | ---: |
| [第一轮](coder15/round1.json) | 46.02 | 432.64 | 234.52 | 1252.27 |
| [第二轮](coder15/round2.json) | 46.75 | 479.64 | 239.94 | 1325.14 |
| [第三轮](coder15/round3.json) | 46.60 | 474.47 | 242.38 | 1330.72 |

五题分别输出 94、116、120、193、111 token，均自然结束，没有触及 768 token 上限。十五次单题输出范围 45.12–47.10 token/s；所有解码间隔合并为 46.45 token/s。连续输出按 `sum(output - 1) / sum(decodeSeconds)` 计算，排除首 token 和单 token 控制题。输入速度按新输入 token 数除以 prefillSeconds 合计计算。

代码题首 token 延迟中位数为 0.223 秒。第一轮控制题包含首次加载和 Metal 编译，首 token 1.697 秒，后两轮为 0.250、0.236 秒；未清空系统文件缓存，不代表设备重启后的冷启动性能。所有记录的热状态均为 nominal。这里只测约 100–200 token 的短代码，没有验证长时间持续负载或大项目。

footprint 与 resident 是不同内存口径，映射的干净权重页影响 resident，不能相加，也不能用 footprint 代表模型总运行内存或文件大小。三轮原始 JSON 和 Metal 日志均在 [coder15](coder15/) 目录。

## 代码执行

手机生成代码。提取完整代码块，不补导入、不修算法，在 Mac 上用 Python 3 和 Swift 编译器执行独立测试。执行子进程限制网络和文件写入，并设超时。这是指定题目的检查结果，不能代替通用编程基准。

| 题目 | 三轮结果 | 独立检查发现 |
| --- | --- | --- |
| Python 合并区间 | 失败 | 原地排序并修改区间子列表，违反“不修改输入” |
| Python LRUCache | 失败 | 缺少 `import collections`，实例化即 NameError |
| Python 高频整数排序 | 通过 | 每轮 210 项断言通过，含频率、并列值顺序、空输入、k 边界、输入不变和固定随机样本 |
| Swift 泛型环形缓冲区 | 失败 | `Element()` 没有初始化约束，无法编译；计数与覆盖逻辑也有缺陷 |
| Swift 二分查找 | 失败 | 命中即返回中间下标，对重复值未返回第一个位置 |

每轮 1/5 完全通过。[完整错误记录](coder15/quality.json)与[原始生成源码](coder15/code-round1/)保留。结果不支持“达到 50 token/s 且能可靠完成编程”；App 接入与 Metal 真机推理已跑通，速度与能力目标尚未达成。

## 复测

先安装最新 Debug App，将同名模型放入 App Documents，解锁手机并保持前台。脚本会重启此 App，运行内置公开题目。

```bash
python3 -B Scripts/benchmark-coder.py --rounds 3 --tokens 768
# 先检查生成源码，再执行质量验证。生成在手机，编译与执行在 Mac。
python3 -B Tests/ReportCoder15.py .build/coder15/results/round[123].json --output .build/coder15/quality
```

iOS Debug、Release 构建及 101 项现有 Python 测试通过。此次没有修改原生计算内核。测速后追加的启动预设只把正常聊天的上下文和回复上限调为与测试一致，没有改变推理路径。
