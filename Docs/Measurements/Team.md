# Qwen4 八线程同步和小批量投影

下一组[专家计算和 App 对照](Fold.md)沿用本页的八线程版本，单独测试三值缓存和取消回调。

2026-12-27，M2 Pro 32 GB，iOS 17.2 arm64 模拟器。以[动态三候选构建](Core.md)为对照。量化 GGUF 的两个分片共 12.63 GB，两版都使用 llama.cpp b13721、8 线程 CPU 权重重排、温度 0、1024 上下文、24 个草稿词表区间和最多三个候选。主模型保持完整词表。没有使用[额外展开缓存](Expand.md)。此次只在模拟器实验构建中启用新代码。

新版完整 App 在编程和写作归纳上分别达到 **56.21 和 39.29 token/s**。独立引擎分别为 65.50 和 48.36 token/s，仍低于 200 token/s。沿用[参考 MobiInfer 的批量验证思路](Depth.md)，这次优化主模型一次验证多行时的 CPU 计算和线程等待。没有调用手机 NPU。模拟器保留新版实验 App，默认构建、真机静态库和手机上的模型均未更改。

## 完整 App

先用上一版做一次[预热](team-app/warm.json)。正式测量按上一版、新版、新版、上一版排列。第一轮先编程再写作，第二轮交换题组顺序。[版本校验](team-app/versions.txt)记录了实际安装的动态库摘要。预热和每组的单字算术检查都不计入速度。每版每轮的两道编程题分别输入 61 和 62 个 token，各输出 256 个。写作与归纳分别输入 37 和 130 个，输出 158 和 256 个。

首词为四次长回答的平均等待，两题总秒为每轮两题总耗时的均值。输入速度只计提示词处理阶段，输出速度按两轮总间隔数除以总解码时间。两组每轮分别有 510 和 412 个间隔。App 与独立引擎各测 24 条，包含单字算术题。成对核对的 3,712 个可见输出 token ID 及各题输入长度全部一致。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [56.82](team-app/prior-code-1.json) | [32.96](team-app/prior-code-2.json) | 41.72 | 1.470 | 15.17 | 42.92 | 672/746 |
| 编程 | 新版 | [57.43](team-app/rows-code-1.json) | [55.04](team-app/rows-code-2.json) | 56.21 | 1.169 | 11.41 | 54.29 | 672/746 |
| 写作归纳 | 上一版 | [30.67](team-app/prior-writing-1.json) | [38.42](team-app/prior-writing-2.json) | 34.11 | 1.801 | 15.73 | 47.34 | 320/522 |
| 写作归纳 | 新版 | [39.73](team-app/rows-writing-1.json) | [38.87](team-app/rows-writing-2.json) | 39.29 | 1.274 | 13.08 | 67.44 | 320/522 |

上一版编程第二轮和写作第一轮明显偏慢，输入处理也有波动。若只看两版各自较快的一轮，编程是 56.82 与 57.43，写作归纳是 38.42 与 39.73。两轮测量足以确认新版能运行并保持输出一致，无法将合并速度的全部差值归于优化。

## 独立引擎

在独立进程中，先用上限 64 的题目分别预热[新版](team-engine/all-chat-warm.json)和[原版](team-engine/base-chat-warm.json)。随后每组按原、新、新、原顺序跑长答。编程题每轮 510 个连续输出间隔，写作归纳 412 个。速度按总间隔数除以总耗时，排除首词等待和结束符。预测耗时按草稿调用数计算，验证耗时按主模型验证批次计算。两轮草稿命中、各深度分布、回退和所有输出词元 ID 均核对一致。

| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [66.15](team-engine/base-code-1.json) | [63.61](team-engine/base-code-2.json) | 64.86 | 2.32 | 40.22 | 672/746 |
| 编程 | 新版 | [66.59](team-engine/all-code-1.json) | [64.46](team-engine/all-code-2.json) | 65.50 | 2.50 | 39.38 | 672/746 |
| 写作归纳 | 上一版 | [46.59](team-engine/base-chat-1.json) | [46.25](team-engine/base-chat-2.json) | 46.42 | 2.37 | 32.65 | 320/522 |
| 写作归纳 | 新版 | [49.15](team-engine/all-chat-1.json) | [47.60](team-engine/all-chat-2.json) | 48.36 | 2.19 | 31.42 | 320/522 |

编程连续输出约快 1.0%，写作归纳约快 4.2%。编程第一轮差距只有 0.44 token/s，且原版两轮相差 2.54 token/s。这组测量不足以确定小幅差异能够稳定复现。

## 每批验证的工作量

在固定三个候选的编程测试中，为[原版](team-engine/prior.txt)和[新版](team-engine/team.txt)分别记录四行验证图。原版与新版的[输出 ID](team-engine/prior.json)和[预测分布](team-engine/team.json)一致。每个进程预先跳过 6 张图，连续测量 32 张。线程 0 记录节点开始和结束的墙钟时间，末尾等待已计入各项。计时会干扰执行，以下数据只用于定位耗时。

| 验证图，毫秒 | 原版 | 实验版 |
| --- | ---: | ---: |
| Q4_K | 9.675 | 9.368 |
| Q8_0 | 2.237 | 2.332 |
| Q5_K | 3.634 | 3.587 |
| BF16 | 1.507 | 1.515 |
| FP32 | 1.076 | 1.068 |
| 专家 | 14.571 | 14.758 |
| 循环层 | 2.233 | 2.128 |
| 其他 | 7.977 | 7.238 |
| 全部 | 42.911 | 41.995 |
| 含末尾等待 | 4.746 | 3.639 |
| 整图中位数 | 41.672 | 40.654 |

从 2,722 次调度减至 2,396 次。每张新图识别出 181 组可合并的操作，减少 326 次独立调度。[校验程序](../../Tests/VerifyCore.py)逐个核对合并的起止位置和其余调度项。每张图有 2,939 次分散计数同步，含运算内部同步。两版都执行 515 个稠密投影、80 个专家计算节点及 30 个循环节点。BF16 输入复用覆盖 704 次投影，省去私有暂存写入的路径覆盖 960 个循环节点。两次采样的 32 张图都没有实际调入页。

图中 Q8_0 从 2.237 增至 2.332 毫秒。单线程合成算子的收益未在该次多线程测量中重现。Q4_K、线程等待和其他节点的耗时有所下降，专家部分略有上升。两版的多项变更叠加，无法将整模差值归因于其中某一项。

## 实现和测试

- [同步](../../Scripts/Native/Team/Phases.h)给每个工作线程独立的 32 位计数器，计数器相距 128 字节。工作线程完成写入后发布进度，读到所有线程到达或超过当前阶段后再继续。支持回绕，线程池的最终汇合保留原实现。只在开启多候选的八线程非参考计算图中使用。其他线程数、参考计算和未选中的调用仍走原屏障。
- [Q4_K](../../Scripts/Native/Team/MultiQ4.h)每次用 LD3 分离四条记录的缩放、最小值和高位，再用 I8MM 计算两行或四行，三行的额外一行用 SDOT。较短的双行分块和过宽输入保留原路径。[Q8_0](../../Scripts/Native/Team/PackedQ8.h)在每个输出列分块中只准备一次交错激活和比例。临时空间不超过每个线程 36 KiB，少于 32 列或宽度超过 8,192 时沿用旧路径。
- [小算子合并](../../Scripts/Native/Team/fusion.patch)沿用原有 b13721 计算函数和全部中间写入。对连续的 8,192 通道卷积和 SiLU，保留每个工作线程负责的 1,024 个通道。形状或缓冲区重叠不满足条件时回退。允许合并的标量或短向量节点依序由线程 0 执行。App 注册了取消回调，保留逐节点取消检查，只单独分配 SiLU 通道。独立引擎不注册该回调，可以启用整组合并。

[内核测试](team-engine/checks.txt)包含跨计数回绕的 65,536 次同步和 2,097,152 次数据读取。Q4_K 和 Q8_0 分别核对 515,088 和 167,580 个结果。另有 648 次实际重排计算图运行，5,745,280 个 FP32 结果逐位相同。[线程池测试](../../Tests/TeamPool.cpp)在 1、4、7、8 个工作线程间切换，共执行 128 次计算，含 19 次取消。[融合测试](../../Tests/Fusion.cpp)在启用与关闭多候选的两种状态下共检查 66 张图，逐字节对照输出和缓冲区边界，覆盖原址、已释放输入的复用、别名、回调、提前取消和不同线程数。[完整引擎测试](team-engine/regression.txt)覆盖续问、截断、取消后重建和内存降档。

## 距离目标

新版编程两轮的 1,020 个间隔共 15.572 秒，含 1.866 秒草稿时间和 13.705 秒验证时间。维持命中率和草稿成本，达到单会话 200 token/s 的 348 批验证平均最多约有 9.29 毫秒，当前 39.38 毫秒。写作归纳同口径约有 5.86 毫秒，当前 31.42 毫秒。首词与结束符使得总验证用时和可见间隔的口径略有不同。固定四行图的稠密投影和专家计算分别约 18 和 15 毫秒，单靠减少节点等待还不够。

## 复现

在已准备好原模型、默认静态库和匹配 b13721 源码的 Apple Silicon Mac 上启动 arm64 模拟器。如有多个设备，用 `SIMULATOR_ID` 指定。先在独立程序中运行下列命令。

```bash
set -eo pipefail
base=$(Scripts/check-depth.sh | tee /dev/stderr | tail -1 | awk '{print $NF}')
team=$(QWEN_DEPTH_TEAM=all Scripts/check-depth.sh | tee /dev/stderr | tail -1 | awk '{print $NF}')
Scripts/check-depth-engine.sh "$team"
Scripts/benchmark-team.sh "$base" "$team"
python3 -B Tests/VerifyTeam.py Docs/Measurements/team-engine
```

`QWEN_DEPTH_TEAM` 默认为 `off`。也可用 `sync`、`dense`、`fusion` 分别构建同步、投影和小算子实验，`compute` 合并同步和投影。与 `--wide` 分开测试。以下命令需要模拟器已经导入模型，会交替安装两份 Debug App，并在结束时保留第二份。

```bash
Scripts/build-depth-app.sh "$base"
Scripts/build-depth-app.sh "$team"
app=DD/Build/Products/Debug-iphonesimulator/Nuvex.app
xcrun simctl install "${SIMULATOR_ID:-booted}" "$base/$app"
SIMCTL_CHILD_QWEN_BENCH_SUITE=code SIMCTL_CHILD_QWEN_BENCH_MTP=1 Scripts/benchmark-simulator.sh qwen4 repack 8 256
QWEN_ROW_DRAFT=24 QWEN_ROW_DEPTH=both Scripts/benchmark-app-rows.sh "$base/$app" "$team/$app"
python3 -B Tests/VerifyTeam.py Docs/Measurements/team-engine Docs/Measurements/team-app
```
