# 参考 MobiInfer 的 Qwen4 模拟器实验

已将单步投机解码接入模拟器 App。后续的[草稿投影](DraftHead.md)和[动态多候选实验](Depth.md)保留相同的本地量化权重，使用内置预测层，无需另装草稿模型。

[专家缓存回放](Compute.md#专家缓存回放)记录多候选验证中每层的实际路由，估算 768 MiB 和 2 GiB 容量下各策略的未命中权重字节数。

后续[解码与内存回收实测](Expand.md)把按需展开的专家缓存接入独立推理程序，并在同一次生成中暂停、强制清空和恢复。

[索引共享与专家合并](Selection.md)在完整模拟器 App 中继续减少主模型验证开销，逐词元对比两轮长答，并按实测命中率换算达到 200 token/s 所需的验证时间。

[多候选专家矩阵实验](Matrix.md)记录了同一份模拟器程序在不同页面调入次数下的耗时，并对照了独立引擎与 App 的实际收益。

[多候选预取实验](Paging.md)把下文的单词元预测扩展到 1 至 4 行验证，并在完整 App 中比较提前提示实际路由的 down 权重和关闭预取。另按真实验证宽度，分别计量路由专家、注意力、循环状态和词表等算子的耗时。

[动态草稿和线性注意力投影](Linear.md)在同一进程比较原版、按分差延长草稿和同时更新 CPU 内核的三个版本，逐批检查实际调度。

2026-12-27，M2 Pro，32 GB 内存，iOS 17.2 arm64 模拟器。实验使用 llama.cpp b13721、原来的 12.63 GB 混合量化 GGUF 和 PLE 分片，CPU 权重重排，8 线程，上下文 1024，温度 0。三题输入分别为 38、37、130 个 token。所有速度都只计算可见输出，剔除每题首 token 前的等待和结束符。独立程序不含 SwiftUI，实际 App 的结果见[模拟器测量](Simulator.md)。

本页数据来自单词元融合版本。新版测试见[循环状态和批量验证](State.md)。如需复现这里的内核路径，请用 `QWEN_SIM_STATE=0 Scripts/build-llama.sh iphonesimulator` 构建，并为双行脚本加 `QWEN_PAIR_FAST=0`。

## 哪些机制可以迁移

[MobiInfer 官方实测表](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/5b8b26ae3b62c9efbb2f4defe4a1382a17a2d1c1/README.md#性能数据)将不同配置分开报告。骁龙 8 Elite Gen 5 的 Hexagon NPU 在 Q2_K、Fast-LES-Q4_0、DFlash2 Q4_0 和 W=192 下，交互投机解码为 76.7 token/s，中文代码为 58.3。4 GB 预算为 24.3，16 GB 分屏游戏为 45.4。约 10 ms 的回收时间对应其分层专家内存池。该项目的[默认下载包](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/5b8b26ae3b62c9efbb2f4defe4a1382a17a2d1c1/README.md#快速开始)约 24.8 GB，含 Hexagon 专用权重。这里没有换用该模型包，也没有在 iOS 复现 NPU、DMA 调度、游戏帧率或热状态。

## 提前一层预测专家

参考[原项目的 LES 说明](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/5b8b26ae3b62c9efbb2f4defe4a1382a17a2d1c1/docs/les/lookahead-expert-scheduling.zh.md)和[路由分数误差修正](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/5b8b26ae3b62c9efbb2f4defe4a1382a17a2d1c1/src/llama-moe-lookahead-momentum.h)。[本地实验](../../Tests/Lookahead.h)只处理单会话、单 token 解码图。第 0 层没有前驱，所以每步预测 39 层。后台串行队列拿到当前层的 2048 维输入快照，与下一层真实的 256 路权重相乘。用上一个 token 的实际分数减去当时的预测分数来校正本次预测，全注意力层系数为 0.75，其他层为 0.50。新问题不沿用残差。

按校正后分数取前 4 个专家，分别给 gate、up、down 的完整内页发送 `MADV_WILLNEED` 提示，或每页主动读一个字节。选择范围受每层预算限制，到达对应的真实计算节点即发出取消信号，计算图结束前等待队列清空。模型始终按实际路由选出 8 个专家，预测失败不会替换真实结果。所有预取均在原映射上进行。调度和统计时间已包含在实验耗时中。

算术、写作、归纳分别输出 1、158、256 个可见 token，每轮共 412 个连续解码间隔。每轮另记录 414 次单步计算，包含生成结束符所需的计算。每次对照都核对全部 415 个可见 ID。第 1、2 轮以替换计算对象的方式运行，顺序相反。第 3、4 轮基于正式重建的静态库，引入只预测、不触页的额外对照。未主动清空系统文件缓存。

| 独立程序 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 合并 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通解码 | [27.60](sim-les-base-1.json) | [30.05](sim-les-base-2.json) | [25.33](sim-les-base-3.json) | [33.40](sim-les-base-4.json) | 28.79 |
| 系统提示 | [30.39](sim-les-advise-1.json) | [33.35](sim-les-advise-2.json) | [32.27](sim-les-advise-3.json) | [33.99](sim-les-advise-4.json) | 32.44 |
| 主动读页 | [28.52](sim-les-touch-1.json) | [29.65](sim-les-touch-2.json) | [31.09](sim-les-touch-3.json) | [32.74](sim-les-touch-4.json) | 30.42 |
| 只做预测 | — | — | [33.01](sim-les-predict-3.json) | [32.76](sim-les-predict-4.json) | 32.88 |

每轮从 129,168 个实际专家位置中预测对 84,862 个，校正后为 94,471 个，即 **65.70% → 73.14%**。直接沿用前一步选择的命中率为 50.29%，排除每道题没有前一步的首次计算。四轮系统提示中 256,365 组完整处理的预取里有 225,970 组实际用到，精确率 **88.14%**，覆盖全部实际位置的 **43.74%**。完整处理包括可能晚到的组，按时完成全部提示的层占 99.08%。页次包含重复页和被中断的组，提示成功不能证明已读入闪存数据。

只比较都有预测对照的第 3、4 轮，系统提示合并 33.11，单做预测 32.88，主动读页 31.90 token/s。系统提示比单做预测快约 0.7%，两次差异方向相反。普通解码也在 25.33 至 33.40 间波动。样本量、系统调度和文件缓存都限制了归因，暂不在 App 默认启用预取。

```bash
# 对已有 .json 和同名 .txt 逐步核对
d=Docs/Measurements
for i in 1 2 3 4; do
    for mode in advise touch predict; do
        k=4
        if [ "$mode" = predict ]; then
            if [ "$i" -lt 3 ]; then continue; fi
            k=0
        fi
        f="$d/sim-les-$mode-$i"
        python3 Tests/CompareLookahead.py "$d/sim-les-base-$i.json" "$f.json" "$f.txt" --budget "$k"
    done
done

# 从默认模拟器静态库与对应的 b13721 源码重跑，输出在 .build/sim-mtp-256-les-*
Scripts/benchmark-lookahead.sh 256
QWEN_LES_K=0 Scripts/benchmark-lookahead.sh 256
```

## DFlash2 投机解码

[脚本](../../Scripts/benchmark-dflash.sh)使用固定版本的第三方 [DBlaze-FT Q4_K_M](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B/tree/4f54d2e66098c7875f8a507e6e45e29dc35318e8)，240,358,144 字节，校验 SHA-256 后只保存在 Mac 的 `.build/dflab`。它是独立的 DFlash2 草稿模型，与[内置 MTP 层](MTP.md)分别测试。App 没有新增权重。主模型仍为原来的两片 GGUF。

[模拟器驱动](../../Tests/SimulatorDFlash.cpp)取第 20、24、28、32、36 层的注意力输入，遵循草稿权重中的 `attn_input` 标记和[上游说明](https://github.com/ggml-org/llama.cpp/pull/33695)。草稿推理与主模型共享线程池。只接受与主模型贪心输出连续一致的前缀，回退余下的缓存位置，并将主模型已确认的特征注入草稿上下文。草稿提出的 token 不计入可见输出。时间含草稿计算、验证和必要的回退。

上限 64，算术题、写作题、归纳题分别输出 1、64、64，以下通过的设置均与主模型逐个 ID 一致。提案数按所有提出的位置统计，第一位命中率只取两道长题。验证次数含末尾不带草稿的批次。各组只测一次，未用最优值替换基准。

| 方案 | 输出 token/s | 第一位命中 | 主模型验证次数 | 验证均耗时 ms |
| --- | ---: | ---: | ---: | ---: |
| [普通解码](sim-dflash-64-baseline.json) | 34.16 | — | 126 | 29.27 |
| [1 个候选](sim-dflash-64-depth1.json) | 26.20 | 45/80 | 81 | 49.90 |
| [2 个候选](sim-dflash-64-depth2.json) | 23.15 | 35/69 | 70 | 65.67 |
| [1 个候选，双行内核](sim-dflash-64-depth1pair.json) | 31.94 | 45/80 | 81 | 43.35 |
| [3 个候选，双行内核](sim-dflash-64-depth3pair.json) | 24.32 | 33/62 | 63 | 72.77 |
| [7 个候选同期普通解码](sim-dflash-64-baseline2.json) | 34.60 | — | 126 | 28.90 |
| [7 个候选，双行内核](sim-dflash-64-depth7pair.json) | 14.55 | 29/60 | 61 | 128.13 |

3 个和 7 个候选最初使用原批量内核，写作第 55 个、归纳第 48 个 token 首次偏离基准。这两次未计入速度表。改用 [Q4_K 和 Q5_K 双行实现](../../Scripts/Native/pair.patch)，将验证阶段长 5 至 8 行的输入也按行对处理，奇数行保留末行单独计算。再次核对 3 个和 7 个候选，三题均通过。完整批量验证的成本随提案长度上升，7 个候选时第 7 位仅命中 1/52。只在实验里使用这一实现。

在 256 上限的长答对照中，[普通解码](sim-dflash-256-baseline.json)为 **33.19 token/s**，[单步草稿加双行内核](sim-dflash-256-depth1pair.json)为 **26.75 token/s**。两题命中 145/267 个提案，主模型调用从 413 次降至 268 次，但平均单次验证从 30.13 ms 升至 49.86 ms，另有草稿阶段 2.04 秒。总共 415 个可见 ID 全部相同。按本次结果继续用普通解码。

```bash
# 只有这条命令会从 Hugging Face 下载额外的草稿权重
Scripts/benchmark-dflash.sh --download
# 后续从 Mac 本地读取，运行普通解码并逐个核对草稿模式的输出
Scripts/benchmark-dflash.sh 64 1
Scripts/benchmark-dflash.sh 64 2
QWEN_DFLASH_PAIR=1 Scripts/benchmark-dflash.sh 64 1
QWEN_DFLASH_PAIR=1 Scripts/benchmark-dflash.sh 64 3
QWEN_DFLASH_PAIR=1 Scripts/benchmark-dflash.sh 64 7
QWEN_DFLASH_PAIR=1 Scripts/benchmark-dflash.sh 256 1
d=Docs/Measurements
python3 Tests/CompareMTP.py "$d/sim-dflash-256-baseline.json" "$d/sim-dflash-256-depth1pair.json"
```

双行实现需要支持 I8MM 的 Apple Silicon Mac 和构建时解压的 b13721 源码。在支持的机器上，草稿长度达到 3 时默认启用双行实现。显式传 `QWEN_DFLASH_PAIR=0` 可复测原批量内核。任何题目的 ID 不符都会使对照脚本返回失败。草稿模型不会传到手机，模拟器实验不会更改已安装的 App。

## 内存告警后的降档与恢复

App 收到告警时停止当前生成，异步卸载模型，并等卸载完成再开始下次生成。仅在模型加载、运行或缓存期间触发临时降档。同一次释放期间重复告警只调整一次，普通后台切换与测速不调整。原始偏好保留，输入框下可恢复。模式、缓存或当前模型变更时清除临时限制。详见[策略与推理入口](../../Backends/LlamaCpp/Apple/LlamaCppBackend.swift)、[资源释放](../../Apps/iOS/LocalChat.swift)和[策略测试](../../Tests/MemoryPolicy.swift)。

- Metal 专家缓存从 2 GiB 降到 768 MiB，再遇告警切到普通 CPU，保持批次不超过 16。
- 普通 Metal 或 CPU 重排模式转为普通 CPU。普通 CPU 模式再次告警后每次将批次上限减半，最小为 1。

在模拟器中用[独立程序](../../Tests/MemoryRelease.swift)运行实际 Qwen4。首题结束后直接触发同一策略，计时范围仅含策略变更和 `await engine.unload()`。约 100 毫秒后再读取一次内存，按策略转为普通 CPU，重答相同的算术题。每次均为输入 38、输出 1，答案为 5，采样 ID 含结束符为 `[20, 248046]`。没有发送系统告警，也不包含等待进行中的请求退出所需的时间。

| 测试 | 释放耗时 ms | 进程占用前后 MiB | 常驻内存前后 MiB | 降档重载至首 token 秒 |
| --- | ---: | ---: | ---: | ---: |
| [1](sim-release-1.json) | 70.31 | 1551.4 → 13.5 | 5323.1 → 131.3 | 0.905 |
| [2](sim-release-2.json) | 75.62 | 1554.9 → 13.1 | 5328.5 → 136.7 | 0.905 |
| [3](sim-release-3.json) | 68.12 | 1551.4 → 14.6 | 5324.9 → 133.1 | 0.887 |

进程占用取自 `phys_footprint`，常驻内存取自 `resident_size`，后者含映射文件页。解除映射不代表系统文件缓存也被清空。上述结果只覆盖模拟器的重排转 CPU。当前版本没有实现推理时原地缩小专家池，真机 Metal 缓存释放速度和内存压力下的稳定性仍未验证。

```bash
Scripts/check-simulator.sh
Scripts/benchmark-memory.sh
```
