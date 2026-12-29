# Qwen4 循环状态和批量验证

2026-12-27，在 M2 Pro、32 GB 内存、iOS 17.2 arm64 模拟器上测量。沿用完整的 12.63 GB 混合量化 Qwen4-35B-A3B 和 PLE，llama.cpp b13721，CPU 权重重排、8 线程、上下文 1024。旧版指[已经融合了单词元专家投影的版本](Simulator.md#专家融合和量化内核)。本轮不操作手机，[原真机数据](README.md)不含这些新内核。

## 应用交错对比

在 iPhone 15 Pro 模拟器上交替安装两份 Debug App，普通解码，温度 0，每题最多 256 个 token。顺序为旧 1、新 1、新 2、旧 2、旧 3、新 3、新版聊天、新 4、旧 4。未清空文件缓存。旧版首轮第一题等待了 10.213 秒，新版首轮为 1.385 秒。两次启动时的缓存条件可能不同，因此两版的首轮都单列，另补第 4 轮，取各自第 2 至 4 轮的中位数。

| App 版本 | 第 1 轮输出 | 第 2 轮输出 | 第 3 轮输出 | 第 4 轮输出 | 输出中位数 | 输入中位数 | 归纳首词中位数 | 三题耗时中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 旧版 | [21.63](sim-state-app-old-1.json) | [31.62](sim-state-app-old-2.json) | [31.93](sim-state-app-old-3.json) | [32.32](sim-state-app-old-4.json) | 31.93 | 71.27 | 1.79 秒 | 16.68 秒 |
| 新版 | [35.07](sim-state-app-new-1.json) | [34.19](sim-state-app-new-2.json) | [33.95](sim-state-app-new-3.json) | [34.14](sim-state-app-new-4.json) | **34.14** | **75.06** | 1.70 秒 | 15.71 秒 |

输入、输出单位均为 token/s。每轮 205 个输入 token，未复用提示缓存。计算输出速度时，两道长题从各自首词起计时，用 412 个连续生成间隔除以合计时间。新版输出中位数提高 **6.93%**，输入提高约 **5.3%**。每个新 token 平均仍需约 29.3 ms，目标 200 token/s 要求 5 ms。

各轮可见回答及全部 417 个采样 ID（含 2 个结束符）都与[原始基准](sim-fusion-app-2.json)一致。另用温度 0.7、种子 7319、每题上限 64 测试[新版聊天](sim-state-app-new-chat.json)，输出 33.47 token/s，合计 129 个可见 token，130 个采样 ID 均与[原聊天基准](sim-fusion-app-chat.json)一致。该轮只检查正常采样路径，不参与中位数。最后恢复新版 App，并对比了模拟器安装包和测试包中的动态库。

## 实现与保护条件

1. [循环状态](../../Scripts/Native/DeltaState.h)仅在单序列、1 至 8 个输入、32 个值头、16 个查询头、每头 128 维的 FP32 图上生效。识别 Gated DeltaNet 后的状态视图与写回操作，验证目标正是原来那块内存、没有额外消费者、没有别名输入、只需要一个快照。每头按行更新，保持上游的点积归约顺序。30 个循环层各省去一次约 2 MiB 的状态复制。验证草稿时先回放已经确认的部分，仍待主模型确认的状态只写在临时区。条件不满足时执行原图。
2. [批量专家](../../Scripts/Native/BatchExperts.h)对 2 至 8 个词元的 gate、up 投影共享输入量化并合并 SwiGLU。按照专家 ID 调度分块，处理同一专家被多次选中、禁用专家和跨距输入。down 投影覆盖 1 至 8 个词元，各个位置独立量化。路由和实际选用的 8 个专家保持不变。
3. [IQ2](../../Scripts/Native/IQ2.h)直接用现有符号表进行向量符号运算，分别处理 IQ2_XS 和 IQ2_XXS。只调整 CPU 运算，保留原 GGUF 文件。
4. 额外的投机实验在 [Q4_K](../../Scripts/Native/PairQ4.h) 双行内核中预先交错激活，在 [Q8_0](../../Scripts/Native/PairQ8.h) 中用 I8MM 同算两行，并为三种格式[并行量化双行输入](../../Scripts/Native/paired-dense.patch)。本轮测量期间，双行内核只链接独立程序。后续版本把双行验证接入了[模拟器 App 的 MTP 选项](AppMTP.md)。

[循环层合成测试](../../Tests/DeltaState.cpp)运行 173 次图，验证 66 次实际融合、48 次回退和 149,483,520 个 FP32 值，包括不同回放长度、保留提交状态与额外消费者。[批量专家测试](../../Tests/BatchExperts.cpp)运行 196 次图，验证 84 次融合、27 次独立 down 运算、15,790,080 个 FP32 值。两项均与原图逐位一致。[IQ2](../../Tests/IQ2.cpp)每种格式各 112,896 行与原实现逐位一致。[Q8 双行](../../Tests/PairQ8.cpp)核对 172,032 个输出。

## 独立进程

每组使用相同的三道题，温度 0，上限 256。算术、写作、归纳的输入为 38、37、130 个 token，可见输出为 1、158、256 个 token。每轮均核对 415 个可见 ID。合并连续解码速度取两轮共 824 个间隔除以两轮实际解码总秒数。算术题、首词耗时和终止标记不计入速度。下列实验使用独立模拟器进程，不含 SwiftUI、文字流式拼接和会话持久化。

### 分项对照

先比较三种实现，第二轮逆序。仅替换静态库的 CPU 计算对象，这组都没有新 IQ2 内核。

| 实现 | 第 1 轮 | 第 2 轮 | 合并 token/s |
| --- | ---: | ---: | ---: |
| 旧版 | [31.61](sim-state-prev-1.json) | [31.52](sim-state-prev-2.json) | 31.57 |
| 循环状态写回、批量专家调度 | [33.84](sim-state-experts-1.json) | [36.54](sim-state-experts-2.json) | 35.14 |
| 仅循环状态写回 | [36.69](sim-state-gdn-1.json) | [36.88](sim-state-gdn-2.json) | 36.79 |

单独修改循环层在这组提高约 16.5%。本组未观察到批量专家调度对普通单步解码的额外加速。

### 整体对照与双行分派检查

第一轮按新版普通、DFlash2、MTP、旧版普通、旧版 DFlash2 的顺序执行，第二轮逆序。新版同时包含循环状态、批量专家与 IQ2 变更。投机实验都最多提出 1 个候选。平均主模型耗时包含无候选的调用，不含草稿耗时。此表的新双行实现只命中了 Q4_K 和 Q5_K，Q8_0 仍执行原有的两次矩阵向量乘法。

| 实现 | 第 1 轮 | 第 2 轮 | 合并 token/s | 主模型每次耗时 ms |
| --- | ---: | ---: | ---: | ---: |
| 旧版普通 | [33.74](sim-state-control-1.json) | [34.65](sim-state-control-2.json) | 34.19 | 29.25 |
| 新版普通 | [38.23](sim-state-single-1.json) | [38.28](sim-state-single-2.json) | **38.26** | 26.14 |
| 旧版 DFlash2 | [30.85](sim-state-dfbase-1.json) | [30.54](sim-state-dfbase-2.json) | 30.69 | 44.32 |
| 新版 DFlash2 | [33.73](sim-state-df-1.json) | [34.22](sim-state-df-2.json) | 33.97 | 39.17 |
| 新版 MTP | [36.81](sim-state-next-1.json) | [35.40](sim-state-next-2.json) | 36.09 | 40.79 |

普通解码比本组旧版快约 11.9%，DFlash2 比本组旧版快约 10.7%。每轮两道长题的 DFlash2 命中 145/267 个候选，MTP 命中 156/257 个候选。前者平均每次主模型调用确认约 1.54 个词元，后者约 1.60 个。算上草稿计算后，两者都比新版普通解码慢。样本只有两轮，同一库在不同时间也会波动。没有把两组增幅相加或当成真机提升。

复查发现，Q8_0 的模板参数是原始类型 `block_q8_0`，实际重排后内存才用 `block_q8_0x4` 解释。旧判断使其自动回退，虽然输出正确，仍无法利用双行计算。修正后，[分派检查](../../Tests/DenseRepack.cpp)分别断言九种矩阵形状在双行、8 线程时调用相应内核，其余线程数和单行必须回退。162 次图执行中观察到 18 次快速分派，861,792 个 FP32 值与单线程逐位一致。计数只链接测试程序。

### 修正后复测写作与归纳

第一轮普通、MTP、DFlash2，第二轮逆序。普通解码与 MTP 复用同一份可执行文件，每次运行启动新进程。两种方法均最多提 1 个候选。每轮所有可见 ID 相同。

| 方案 | 第 1 轮 | 第 2 轮 | 合并 token/s | 主模型调用总数 | 候选命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 | [35.89](sim-state-plain-1.json) | [38.00](sim-state-plain-2.json) | **36.92** | 826 | — |
| MTP | [34.81](sim-state-quick-1.json) | [38.23](sim-state-quick-2.json) | 36.44 | 516 | 312/514 |
| DFlash2 | [34.52](sim-state-draft-1.json) | [34.27](sim-state-draft-2.json) | 34.39 | 536 | 290/534 |

相对这一组普通解码，MTP 慢 1.29%，DFlash2 慢 6.84%。用连续生成间隔数除以主模型调用数，可得每次调用平均完成的间隔数。要追平普通解码，在当前平均耗时下，这一数值至少要达到普通解码速度乘以每次调用分摊的总解码时间。MTP 实际 1.597，需 1.618。DFlash2 实际 1.537，需 1.650。这组差距不支持在日常聊天中默认启用投机解码。两组普通基线有波动，无法仅凭上述数字判断 Q8 单项对整模速度的影响。

## 中文编程题

[测试问题](../../Tests/SimulatorMTP.swift)包括算术控制题、Swift 环形缓冲区与 XCTest、Python 区间合并与单元测试。输入为 38、61、62 个 token。可见输出为 1、256、256 个 token。两道编程题均到达上限，以下只比较速度和生成一致性，没有执行生成的代码。每轮核对 513 个可见 token ID，用两道长题的 510 个连续生成间隔计速，包括提案、主模型验证和回退。

| 初次对照 | 同期普通解码 token/s | 投机解码 token/s | 候选命中 |
| --- | ---: | ---: | ---: |
| 内置 MTP，原密集投影 | [33.57](sim-state-code-baseline.json) | [38.78](sim-state-code-mtp.json) | 247/261 |
| 内置 MTP，Q4、Q5 双行 | [37.55](sim-state-code-pair-baseline.json) | [44.83](sim-state-code-pair.json) | 247/261 |
| DFlash2，Q4、Q5、Q8 双行 | [38.49](sim-state-code-dfbase.json) | [42.97](sim-state-code-dflash.json) | 242/266 |

MTP 第一位置的命中率为 94.6%，DFlash2 为 91.0%。第一组 MTP 使用主库，第二组在修复 Q8 分派前执行，DFlash2 在修复后重新编译。各组顺序运行，普通解码本身也有明显波动。

### 修正后交错对照

MTP 和普通解码共用同一程序，两次顺序分别为 MTP → 普通、普通 → MTP。两组之间还测试了多候选。DFlash2 列出上表中修复后取得的首轮以及独立复测，使用同一草稿和相同问题。每个合并值来自 1,020 个连续生成间隔。

| 方法 | 第 1 轮 | 第 2 轮 | 合并 token/s | 两题总耗时均值 | 主模型调用总数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 | [36.13](sim-state-code-plain.json) | [38.37](sim-state-code-plain2.json) | 37.22 | 15.37 秒 | 1,020 |
| MTP，1 个候选 | [44.99](sim-state-code-quick.json) | [45.29](sim-state-code-quick2.json) | **45.14** | 13.05 秒 | 526 |
| DFlash2，1 个候选 | [42.97](sim-state-code-dflash.json) | [39.91](sim-state-code-df2.json) | 41.38 | 14.07 秒 | 536 |

两题总耗时包含读取提示和首词等待，不含进程启动和初次加载模型。与普通解码相比，内置 MTP 合并提速 **21.29%**，DFlash2 提速 **11.19%**。MTP 平均每次主模型调用完成 1.939 个连续输出间隔，超过持平所需的 1.599 个。这个结果仅适用于这里的两道编程题、贪心采样和当前权重。MTP 可复用 GGUF 已有的预测层，不需要额外下载草稿模型。本页的 App 数据来自未加载预测层的版本。

### 一次提多个候选

下列配置各跑一轮。命中数是全部位置合计，后续位置只有在前缀全部正确后才可接受。DFlash2 的数字是算法名称的一部分，下表另列其候选长度。

| 方法 | 候选上限 | 输出 token/s | 主模型调用 | 每次验证 ms | 候选命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MTP | 2 | [44.41](sim-state-code-mtp2.json) | 182 | 55.56 | 328/362 |
| MTP | 3 | [42.89](sim-state-code-mtp3.json) | 149 | 68.49 | 361/442 |
| DFlash2 | 2 | [39.51](sim-state-code-depth2.json) | 188 | 57.58 | 322/374 |
| DFlash2 | 3 | [44.31](sim-state-code-depth3.json) | 151 | 66.56 | 359/449 |
| DFlash2 | 7 | [35.89](sim-state-code-depth7.json) | 102 | 123.91 | 408/706 |

DFlash2 一次提 7 个候选时，第一个位置接受 92/101，最后一个位置只接受 30/100。主模型调用次数减少，但验证一次需要 123.91 ms，尚未包括草稿开销。在这一组中，继续增加候选数没有让整段输出更快。

## 内存占用与释放

App 的第 2 至 4 轮结束时，进程占用峰值的中位数从 1,580.96 增至 1,586.61 MiB。常驻内存峰值从 8,370.05 增至 8,393.95 MiB，包含映射文件页。这些值来自模拟器进程，不能用来推算真机内存上限。两片权重在磁盘上的大小保持不变。

用新版模拟器库按[原测试方式](Lookahead.md#内存告警后的降档与恢复)重新跑三轮。独立进程在回答算术题后模拟内存告警，计时范围只含策略切换和完整卸载，约 100 ms 后再读内存，之后切到普通 CPU 并重新回答。释放前后均为 38 个输入、1 个可见输出，答案为 5，含结束符的两个 ID 一致。

| 轮次 | 卸载 ms | 进程占用前后 MiB | 常驻内存前后 MiB | 恢复首词秒 |
| --- | ---: | ---: | ---: | ---: |
| [1](sim-state-release-1.json) | 69.22 | 1548.7 → 20.8 | 5328.0 → 136.6 | 0.884 |
| [2](sim-state-release-2.json) | 62.59 | 1554.5 → 12.8 | 5328.1 → 136.7 | 0.870 |
| [3](sim-state-release-3.json) | 58.83 | 1553.9 → 24.5 | 5331.2 → 139.7 | 0.878 |

卸载中位数为 **62.59 ms**，恢复首词中位数为 **0.878 秒**。这里会结束当前推理并卸载整个引擎，未实现持续推理中的专家池缩容。常驻内存下降包含映射文件的解除映射，系统仍可能保有文件缓存。未测量真机内存告警或与游戏并行的表现。

## 复测

在工程根目录执行。前两行只读取已有测量记录，无需设备或权重。

```bash
python3 -B Tests/VerifyState.py
python3 Scripts/metrics.py --sampling Docs/Measurements/sim-state-app-new-[234].json
```

以下步骤使用已启动的 arm64 iOS 模拟器，Mac 需要支持 I8MM。主模型两片已存入 `Models/`。已有模拟器库和权重时可以跳过重建和拷贝。首次准备草稿模型可单独运行 `Scripts/benchmark-dflash.sh --download`，只下载到 Mac。DFlash2 实验之外不需要该文件。

```bash
Scripts/build-llama.sh iphonesimulator
Scripts/check-simulator.sh
Scripts/simulator.sh qwen4
Scripts/benchmark-simulator.sh qwen4 repack 8 256
Scripts/benchmark-memory.sh
QWEN_MTP_PAIR=1 Scripts/benchmark-mtp.sh 256
QWEN_DFLASH_PAIR=1 Scripts/benchmark-dflash.sh 256 1
QWEN_BENCH_SUITE=code QWEN_MTP_EXTENDED=1 Scripts/benchmark-mtp.sh 256
for depth in 1 2 3 7; do
    QWEN_BENCH_SUITE=code QWEN_DFLASH_PAIR=1 Scripts/benchmark-dflash.sh 256 "$depth"
done
```

复现本页 App 的旧构建参数时用 `QWEN_SIM_PAIR=0 Scripts/build-llama.sh iphonesimulator` 禁用双行内核，并保持 App 的 MTP 关闭。每次重新测量前保存上次的 `.build/` 结果。普通问题和编程题分别写到 `sim-mtp-256-*.json` 和 `sim-mtp-code-256-*.json`。App 用 `QWEN_SIM_STATE=0 Scripts/build-llama.sh iphonesimulator` 重建可复测旧版，测试旧库也应给 `Scripts/check-simulator.sh` 加 `QWEN_SIM_STATE=0`。独立程序的旧双行内核用 `QWEN_PAIR_FAST=0`。复测后按默认选项重新构建即可恢复新版。

