# Qwen4 模拟器验证计算与专家缓存

后续[三、四输入专家计算与更长的预测窗口](ExpertTiles.md)继续使用相同权重。复测本页的 CPU 对照需要设置 `QWEN_SIM_MULTI_EXPERT=0`。

2026-12-27，M2 Pro，32 GB 内存，iOS 17.2 arm64 模拟器。继续使用 llama.cpp b13721 和原有 12.63 GB 量化 GGUF。两版均使用 [1 至 3 个动态候选](Depth.md)、24 个草稿词表区间、CPU 权重重排、8 线程、上下文 1024、温度 0。没有改动 iPhone 或两份权重。

**结果**　新版 App 编程 54.03、写作归纳 41.86 token/s。预热后的编程表现与上一版相近。独立引擎编程提高约 4.2%，写作归纳下降约 3.1%。尚无跨任务稳定提速的证据。下文的 GPU 计算和缓存回放都是单独的实验，未接入聊天路径。

## 完整 App

用同一个模拟器交替安装上一版、新版、新版、上一版。第二轮反过来跑题组。每组先做一道单词元算术题，再做两道长答。全程无提示缓存。每版 12 条独立记录的 1,862 个采样 ID（包括结束符）与普通贪心解码全部一致。还检查了[安装版本](compute-app/versions.txt)、候选数、命中数、验证批次与回滚分布。

下表只汇总长答。连续输出用首词后的可见 token 间隔总数除以相应总耗时。首词秒数包含请求准备，输入速度只计算提示处理。两题总秒是两轮中每轮两道长答总时间的平均值。编程题输入分别为 61、62 个 token，各输出 256 个。写作和归纳输入分别为 37、130 个，输出分别为 158、256 个。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [28.73](compute-app/prior-code-1.json) | [54.08](compute-app/prior-code-2.json) | 37.52 | 2.013 | 17.62 | 31.09 | 672/746 |
| 编程 | 新版 | [54.01](compute-app/rows-code-1.json) | [54.05](compute-app/rows-code-2.json) | 54.03 | 0.896 | 11.24 | 71.27 | 672/746 |
| 写作归纳 | 上一版 | [30.56](compute-app/prior-writing-1.json) | [41.08](compute-app/prior-writing-2.json) | 35.04 | 1.657 | 15.12 | 51.43 | 320/522 |
| 写作归纳 | 新版 | [41.20](compute-app/rows-writing-1.json) | [42.53](compute-app/rows-writing-2.json) | 41.86 | 1.209 | 12.30 | 71.07 | 320/522 |

上一版和新版在首轮编程前的算术题分别等了 11.86 和 1.45 秒才看到首词。第二轮编程 54.08 和 54.05 基本持平，写作归纳 41.08 和 42.53 相差约 3.5%。两轮合并受首次运行状态影响，不能把差距都归于 CPU 改动。上一版和新版进程占用峰值分别为 1669.8 和 1658.4 MiB，口径为 phys_footprint，含文件映射的常驻内存另见原始记录。

## 独立引擎

两版各用 64 个 token 上限的写作题预热一次。每个题组按上一版、新版、新版、上一版顺序，分别启动独立进程。预测耗时按草稿调用数计算，验证耗时按主模型批次数计算，单位均为毫秒。

| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [59.71](compute-engine/base-code-1.json) | [59.47](compute-engine/base-code-2.json) | 59.59 | 2.56 | 43.71 | 672/746 |
| 编程 | 新版 | [63.03](compute-engine/all-code-1.json) | [61.19](compute-engine/all-code-2.json) | 62.10 | 2.43 | 41.99 | 672/746 |
| 写作归纳 | 上一版 | [46.78](compute-engine/base-chat-1.json) | [44.25](compute-engine/base-chat-2.json) | 45.48 | 2.28 | 33.45 | 320/522 |
| 写作归纳 | 新版 | [45.02](compute-engine/all-chat-1.json) | [43.18](compute-engine/all-chat-2.json) | 44.08 | 2.38 | 34.50 | 320/522 |

[IQ2_XXS](../../Scripts/Native/IQ2Rows.h) 和 [IQ2_XS](../../Scripts/Native/IQ2Shared.h) 共享 1 KiB 符号表。原来的按位异或和减法改为带符号乘法，单输入 XXS 按 64 位解包。[RMS 归一化](../../Scripts/Native/rms.patch)将 2 至 4 个词元的各行分给 8 个工作线程。每行仍按原顺序做 FP32 平方和双精度求和。遇到内存重叠时退回原路径。[卷积输入转置](../../Scripts/Native/SmallOps.h)新增 6、7、12、13 列。模拟器普通库也包含这些改动。三四行联合矩阵乘和动态候选只在实验版启用。

核验了 128 种 IQ2 符号组合、3,092,480 个 RMS 结果和 10,090,375 个小算子结果。[真实 App 引擎回归](compute-engine/regression.txt)中，128 个编程词元包含 17 批三候选和一次双词元回滚，追问复用 188 个词元。第 34 个词元后取消，重试时未复用不完整缓存。另测了长度上限 1 至 3、非零温度回退和内存降档。

## 距离 200 token/s

当前 App 编程和写作归纳平均每个输出间隔为 18.51 和 23.89 毫秒。目标为 5 毫秒。以独立引擎的两轮编程为例，1,020 个输出间隔允许总计 5.10 秒，生成草稿已用 1.814 秒。若提案和命中保持不变，348 批验证平均最多只能分到 9.44 毫秒，当前为 41.99 毫秒。

另用固定三候选采集[四行计算图](compute-engine/trace4.txt)，[回答 ID](compute-engine/trace4.json)与贪心解码一致。丢弃前 6 张图，随后 32 张单图中位数 45.16 毫秒。按节点均值求和为 47.15 毫秒，其中稠密乘法 19.89，专家 17.12，循环层 2.33，其他 7.81，均含同步。稠密乘法和专家合占约 78.5%。窗口内进程缺页 51,584 次，系统报告实际调入 35 次。该数据来自单独进程，不能当作手机冷启动闪存流量。

## 把词表的一部分交给 Metal 是否更快

在[单独测试程序](../../Scripts/check-metal-projection.sh)中，CPU 先用固定三步预测完成两道编程题，[全部可见 token ID](projection/code.json)与普通贪心解码一致。测试程序在内存中保留第 1、8、32 次四行输出投影的量化激活和 CPU 结果，随后才单独运行 [Metal](../../Tests/MetalProjection/Projection.metal)。对每组输入，分别核对 4 × 248,320 个 FP32 分数，共 2,979,840 个。所有实现均逐位相同。GPU 未参与生成。采样程序未写出权重或激活。

| 四行输出投影 | 中位毫秒 | 计时范围 |
| --- | ---: | --- |
| 引擎内 CPU，8 线程 | 2.4991 | 147 次四行投影，含开始与结束同步 |
| Metal 直接读取 Q4_Kx8 | 11.7036 | 9 次，含输入复制、提交和等待 |
| Metal 权重预转置 | 56.3728 | 同上，不计权重转换 |
| GCD 全 CPU | 2.6272 | 9 次，以下四组交错运行 |
| GCD + GPU 处理 1/16 词表 | 2.7747 | 含 CPU 并行计算、GPU 等待和结果合并 |
| GCD + GPU 处理 2/16 词表 | 2.6639 | 同上 |
| GCD + GPU 处理 3/16 词表 | 3.3506 | 同上 |

[原始测量](projection/measurement.txt)使用墙钟时间。每个独立实现均先跑 3 次预热，计时排除初始化、权重上传和结果核对。混合对照用 GCD 将 CPU 工作分为 32 份，实际线程数由系统决定，与引擎线程池不同。最快的混合方案与 GCD 对照耗时区间重叠，没有观察到加速。该模拟器的 Metal 设备报告单缓冲区最大 256 MiB，因此完整的 286,064,640 字节输出矩阵分成两半。此处仅测试一层，不能据此判断 iPhone 上的 GPU 或神经网络引擎速度。

## 专家缓存回放

参考 [MobiInfer 的按需读取和预取](Lookahead.md)，在主模型计算门控矩阵之前记录 40 层实际路由。逐步核对[编程记录](expert-routes/code.txt)和[写作归纳记录](expert-routes/chat.txt)的层序、各行 8 个专家、批次大小和三个权重矩阵的总字节数。另核对[编程](expert-routes/code.json)及[写作归纳](expert-routes/chat.json)的输出 ID 和预测分布。记录过程产生额外开销，其生成时间未计入速度对照。

同层、同一验证批次中重复使用的专家只请求一次。每个专家按实际 gate、up、down 权重总大小计费，40 层全部专家合计 7,398,752,256 字节。两道编程长答共 174 批、547 行、510 个输出间隔，批内去重节省 34.20% 的逻辑请求，剩余每间隔 163.18 MB。写作归纳为 254 批、515 行、412 个间隔，去重节省 26.20%，剩余每间隔 213.28 MB。包括被拒绝的候选和用于判断结束的计算，排除提示、草稿模型和算术题。

[回放程序](../../Tests/CacheReplay.py)在每道题开始时清空假想缓存。全局 LRU 按字节淘汰最久未访问的专家。其他方案按层权重比例分配，每层分别容纳 27 或 74 个完整专家。每批先统计命中，然后再分配位置。超容量时允许直接读取不保留。保护高频方案优先保留至多半层的高频旧项，其他位置按最近访问排序。频率准入方案允许计算后直接丢弃新项。两种方案均每 32 批将累计频次减半。Belady 使用未来路由给出固定分层容量下的乐观下界，无法在线部署。

下表为每个输出间隔未命中的权重 MB，越小越好。[完整统计](expert-routes/replay.txt)同时列出按字节计的命中率和目标速度下的逻辑流量。

| 缓存和任务 | 全局 LRU | 分层 LRU | 保护高频 | 频率准入 | 分层理想下界 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 768 MiB 编程 | 75.87 | 70.53 | **65.92** | 66.29 | 43.94 |
| 768 MiB 写作归纳 | 58.47 | 59.39 | **52.42** | 54.85 | 34.67 |
| 2 GiB 编程 | 30.02 | 31.54 | 29.72 | **29.15** | 20.35 |
| 2 GiB 写作归纳 | **18.19** | 20.27 | 19.82 | 19.11 | 15.13 |

小缓存下保护高频相对全局 LRU 少请求约 13.1% 和 10.3%。2 GiB 下两类任务没有共同的最优在线策略。若以 200 token/s 生成，768 MiB 保护高频的未命中数据相当于 13.18 和 10.48 GB/s。系统文件缓存、预取、页对齐和设备带宽均会影响实际读盘量和等待时间。这些数据只用于选择下一步实测方案，没有改变 App 缓存策略，也不能证明手机能达到该速度。

## 复测

在支持 I8MM 的 Mac 上启动一台 arm64 模拟器，准备两份本地权重。构建命令见[多候选实验](Depth.md)。下列命令中的 `build` 为 `Scripts/check-depth.sh` 产生的相对目录。计时、路由和 Metal 三个测试各启动独立进程。

```bash
Scripts/check-depth-engine.sh "$build"
Scripts/profile-verification.sh --depth "$build"
Scripts/profile-verification.sh --routes "$build"
Scripts/check-metal-projection.sh "$build"
Scripts/build-depth-app.sh "$build"
```

如需重建上一版，可在工程的独立副本中运行 `patch -p1 < Docs/Measurements/compute-engine/reproduce-prior.patch` 还原四处内核文件和配套测试。两个版本都用 `QWEN_SIM_MULTI_EXPERT=0 Scripts/build-llama.sh iphonesimulator` 重新构建模拟器库并运行多候选构建步骤。将上一版的整个构建目录保存为 `prior` 指向的路径。以下 App 对照会交替安装，结束后保留新版。

```bash
Scripts/benchmark-verification.sh --depth "$prior" "$build"
product=DD/Build/Products/Debug-iphonesimulator/Nuvex.app
QWEN_ROW_DRAFT=24 QWEN_ROW_DEPTH=both Scripts/benchmark-app-rows.sh "$prior/$product" "$build/$product"
```

以下命令只验证已保存的数据，无需设备或模型。

```bash
m=Docs/Measurements
python3 -B Tests/VerifyRowKernels.py --target-depth "$m/compute-engine"
python3 -B Tests/VerifyRowKernels.py --app-depth-kernels "$m/compute-app"
python3 -B Tests/TraceVerification.py --four "$m/compute-engine/trace4.txt"
python3 -B Tests/TraceExpertRoutes.py "$m/expert-routes"
python3 -B Tests/CompareMTP.py "$m/sim-state-code-baseline.json" "$m/projection/code.json"
python3 -B -m unittest discover -s Tests -p 'Test*.py'
```
