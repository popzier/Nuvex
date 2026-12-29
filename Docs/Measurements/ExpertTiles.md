# Qwen4 专家计算与预测长度实测

后续[投影与循环状态测试](Core.md)保留三候选上限，优化主模型验证。复测本页实验时，给 `Scripts/check-depth.sh` 和 `Scripts/check-depth.sh --wide` 设置 `QWEN_DEPTH_CORE=0`。

2026-12-27，M2 Pro，32 GB，iOS 17.2 arm64 模拟器。使用原来的 12.63 GB 量化 GGUF、llama.cpp b13721、CPU 权重重排、8 线程、温度 0、1024 上下文。这里只测 Mac 上的 iOS 模拟器，没有更新 iPhone。承接[上次计算和路由统计](Compute.md)。

## 完整 App

新旧版本都使用 24 个草稿区间和最多 3 个候选。先用旧版完整跑一次[编程预热](tiles-app/warm.json)，再按[旧、新、新、旧](tiles-app/versions.txt)顺序安装，第二轮反转任务顺序。每组一道算术、两道长答。核对所有题目、回答、候选数、命中、回滚和每个采样 ID。每版 12 条记录共 1,862 个采样 ID（含结束符），全部与普通解码一致。[真实引擎回归](tiles-engine/regression.txt)另测了追问、取消和降档。

下表只汇总长答。编程输入分别为 61 和 62 个 token，均输出 256 个。写作归纳输入分别为 37 和 130 个，输出 158 和 256 个。输出按首词后的可见间隔总数除以对应耗时计算。输入按无缓存提示长度除以提示处理时间计算。平均首词时间包括请求准备，平均两题总时间含首词。预热另列，不进入均值。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [46.34](tiles-app/prior-code-1.json) | [54.60](tiles-app/prior-code-2.json) | 50.13 | 1.336 | 12.85 | 47.30 | 672/746 |
| 编程 | 新版 | [56.92](tiles-app/rows-code-1.json) | [53.80](tiles-app/rows-code-2.json) | 55.32 | 0.899 | 11.02 | 71.35 | 672/746 |
| 写作归纳 | 上一版 | [32.98](tiles-app/prior-writing-1.json) | [42.68](tiles-app/prior-writing-2.json) | 37.21 | 1.539 | 14.20 | 55.52 | 320/522 |
| 写作归纳 | 新版 | [41.97](tiles-app/rows-writing-1.json) | [41.34](tiles-app/rows-writing-2.json) | 41.65 | 1.250 | 12.43 | 68.72 | 320/522 |

尽管先跑了一轮预热，第一轮编程算术题的首词仍分别用时 10.16 和 1.43 秒。首轮旧版提示处理明显更慢，第二轮新版两组输出均略低于旧版，无法据此确认有稳定的端到端提速。进程占用峰值从 1672.9 到 1664.2 MiB，使用 phys_footprint 口径。

## 独立程序

两版各做一次 64 token 的写作预热。同一题组单独启动四个进程，按旧、新、新、旧顺序运行。所有输入、可见输出 ID 和预测统计一致。

| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [60.77](tiles-engine/base-code-1.json) | [57.69](tiles-engine/base-code-2.json) | 59.19 | 2.49 | 44.19 | 672/746 |
| 编程 | 新版 | [60.14](tiles-engine/all-code-1.json) | [60.18](tiles-engine/all-code-2.json) | 60.16 | 2.44 | 43.48 | 672/746 |
| 写作归纳 | 上一版 | [44.09](tiles-engine/base-chat-1.json) | [45.54](tiles-engine/base-chat-2.json) | 44.80 | 2.33 | 33.96 | 320/522 |
| 写作归纳 | 新版 | [44.52](tiles-engine/all-chat-1.json) | [45.32](tiles-engine/all-chat-2.json) | 44.92 | 2.31 | 33.86 | 320/522 |

## 同一专家处理多条输入

参考 MobiInfer [减少专家权重搬运的思路](Lookahead.md)，这里先减少已选中专家的重复解包。在[编程](expert-routes/code.txt)和[写作归纳](expert-routes/chat.txt)的实际路由里，分别有 27.44% 和 1.23% 的专家请求与同批另外两条或三条输入共用一个专家。统计按一次验证、同一层内的专家编号分组，包括算术题。每个位置选八个专家，按请求次数计数。

模拟器 [IQ1_S、IQ1_M](../../Scripts/Native/IQ1Multi.h) 和 [IQ2_XXS](../../Scripts/Native/IQ2Multi.h) 的 NEON 运算可以为三条或四条输入共用一次权重解包。保留单输入和双输入路径。[调度代码](../../Scripts/Native/BatchExperts.h)按 64 个输出通道切分 gate 和 up，按 256 个输出通道切分 down。批次至少三行时，线程按专家轮转领取分块。IQ2_XS 的 down 沿用双输入计算。权重量化格式和存储大小都没变。

[独立回放程序](../../Tests/ReplayExperts.cpp)用映射的原模型权重、真实路由和可复现的合成输入，测连续 40 层专家运算。先用未融合实现计算参考值，再做预热。各模式轮流排在不同位置，第二轮反向排列。表内为每批中位数，单位毫秒。原实现按专家依次领取分块，最多两输入共用权重。完整的四组对照及四分位数见[回放数据](tiles-engine/experts.txt)。

| 来源 | 每批输入 | 批数 | 原实现，正序 | 只共用解包 | 只轮转 | 两项均开 | 原实现，反序 | 两项均开，反序 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 4 | 32 | 16.917 | 15.919 | 16.541 | 15.115 | 17.039 | 15.372 |
| 编程 | 3 | 24 | 13.220 | 12.404 | 13.101 | 12.070 | 13.386 | 12.484 |
| 写作归纳 | 2 | 24 | 8.512 | 8.470 | 8.311 | 8.478 | 8.655 | 8.619 |

四行时两轮中位耗时分别减少 10.7% 和 9.8%。每轮每种模式均逐位比对 83,886,080 个四行 FP32 输出、47,185,920 个三行输出和 31,457,280 个双行输出。双行不会进入新增路径，可用作噪声对照。另有 136,080 个新内核数值测试和 196 次专家图测试，后者的 15,790,080 个 FP32 输出逐位一致。这些局部结果不能直接换算成整机输出提升。

## 测试更长的预测窗口

[逐位置探测](draft-survey/estimates.txt)在每个已确认位置向前预测七次，撤回所有草稿状态，主模型只前进一步。[编程](draft-survey/code.json)和[写作归纳](draft-survey/chat.json)的最终输出 ID 均与普通解码一致。逐个位置推进与成批验证的中间状态可能有差异。以三候选为例，探测估算需 176 和 256 次验证，实际为 174 和 254 次。因此只用探测选出值得试的上限，速度和命中一律以整模运行为准。

[扩展实现](../../Scripts/Native/Depth/wide.patch)由独立测试程序按需启用。验证包含一个当前词元和最多七个候选。五至八行分别按 3+2、4+2、4+3、4+4 处理量化投影。浮点投影用独立单行计算核对奇数行尾部，并扩大循环层临时状态空间。测试覆盖 1,296 次重排计算图、563 次循环状态计算图和 367,488 个与独立单词元投影逐位一致的浮点值。

草稿模型会将两个词元的四路隐藏状态拼成八行。早期实验只检查行数，误把这一步算作主模型验证，三候选编程组的命中数从 336/373 变成 335/376。现在仅当主模型显式申请相同行数的验证批次时启用扩展路径。两轮三候选编程的候选数、命中、回退和批次分布已与原实现一致。早期结果不计入下表。

预热后，编程按 3、5、7、7、5、3 顺序运行，写作归纳按 3、7、5 各跑一次。每组都与普通解码逐词元核对。下表汇总两道长答，横线表示没有第四个或更后的候选。

| 任务 | 最多候选 | 第 1 轮 | 第 2 轮 | 输出 token/s | 每轮验证批次 | 验证 ms/批 | 每轮草稿命中 | 第四个及以后命中 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 3 | [58.82](tiles-wide/code-dynamic-1.json) | [59.01](tiles-wide/code-dynamic-2.json) | 58.91 | 174 | 43.91 | 336/373 | — |
| 编程 | 5 | [61.12](tiles-wide/code-dynamic5-1.json) | [55.39](tiles-wide/code-dynamic5-2.json) | 58.11 | 154 | 50.04 | 356/416 | 71/94 |
| 编程 | 7 | [57.15](tiles-wide/code-dynamic7-1.json) | [57.92](tiles-wide/code-dynamic7-2.json) | 57.53 | 149 | 52.10 | 361/427 | 102/135 |
| 写作归纳 | 3 | [45.19](tiles-wide/chat-dynamic-1.json) | — | 45.19 | 254 | 33.73 | 160/261 | — |
| 写作归纳 | 5 | [45.67](tiles-wide/chat-dynamic5-1.json) | — | 45.67 | 252 | 33.56 | 162/265 | 1/3 |
| 写作归纳 | 7 | [46.41](tiles-wide/chat-dynamic7-1.json) | — | 46.41 | 252 | 33.00 | 162/266 | 1/4 |

编程组的上限从 3 增到 7，每轮少做 25 批验证，每批却多用 8.19 毫秒，还多运行了 54 次草稿层。七候选的两轮速度都低于三候选。五候选在第一轮最快，反向复测时最慢。写作归纳只测一轮，七候选配置在第四个及更后的候选中只命中一次，难以把速度差归因于预测窗口变长。模拟器实验版 App 继续使用最多三个候选。

## 离 200 token/s 还有多远

三候选独立程序的编程长答共用 2.032 秒预测、15.282 秒验证，验证占两阶段合计时间的 88.3%。写作归纳分别为 0.584 和 8.567 秒，验证占 93.6%。验证计时包括主模型计算、采样、保存状态及必要的回滚。写作自然结束时还要计算结束符，这部分计入阶段耗时，排除在可见输出速度之外。

两轮编程共 1,020 个连续解码间隔，目标时间为 5.10 秒。假设保留当前的命中率、348 次验证和草稿耗时，则每批验证时间需要从 43.91 毫秒降到约 **8.82 毫秒**。即便草稿完全免费，单靠当前的验证速度也只能达到约 66.7 token/s。这是针对本轮模拟器负载和批次数的估算。真机最近一次长答实测见[原始记录](README.md)。

## 复测

使用已启动的 arm64 模拟器和本地模型。若有多台模拟器，先用环境变量 `SIMULATOR_ID` 指定设备。以下命令中，独立测试不会替换模拟器中的 App。第一条构建会更新模拟器静态库。要构建上一版对照，给第一条命令加上 `QWEN_SIM_MULTI_EXPERT=0`。

```bash
Scripts/build-llama.sh iphonesimulator
Scripts/check-simulator.sh
build=$(Scripts/check-depth.sh | tee /dev/stderr | tail -1 | awk '{print $NF}')
Scripts/check-depth-engine.sh "$build"
Scripts/benchmark-expert-tiles.sh "$build"
Scripts/survey-drafts.sh "$build"
wide=$(Scripts/check-depth.sh --wide | tee /dev/stderr | tail -1 | awk '{print $NF}')
Scripts/benchmark-wide.sh "$wide"
```

构建三候选 App 可使用 `Scripts/build-depth-app.sh "$build"`，具体安装和测量方式见[动态候选实测](Depth.md)。核对本次保存的结果可运行以下脚本。

```bash
python3 -B Tests/VerifyRowKernels.py --app-depth-kernels Docs/Measurements/tiles-app
python3 -B Tests/VerifyRowKernels.py --target-depth Docs/Measurements/tiles-engine
python3 -B Tests/SurveyDrafts.py Docs/Measurements/draft-survey
python3 -B Tests/VerifyWide.py Docs/Measurements/tiles-wide
```
