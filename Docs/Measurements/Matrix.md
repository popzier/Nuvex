# Qwen4 多候选验证中的专家矩阵计算

2026-12-27，M2 Pro 32 GB，iOS 17.2 的 iPhone 15 Pro 模拟器。使用 llama.cpp b13721、8 线程 CPU 权重重排、温度 0、1,024 上下文。保留 12.63 GB 的两片 Qwen4-35B-A3B 量化 GGUF，主权重为 UD-IQ1_S，PLE 为 Q1_0。两版都基于[索引共享和专家合并](Selection.md)，使用内置 MTP 每批提议 1 至 3 个候选。草稿投影使用 24 个词表区间和末尾特殊词元，主模型验证全部 248,320 项，未开启额外的展开缓存。

**未在模拟器保留本轮矩阵内核。** 完整 App 两轮合并后，编程从 51.06 降至 40.93 token/s，写作归纳从 34.45 降至 33.24 token/s。[安装记录](matrix-app/installed.txt)已核对恢复到上一版。独立程序的编程收益没有在 App 复现。常规 Xcode 构建未启用这些内核，iPhone 库和手机上的模型未改动。[真机长答](README.md)上次合并为 8.63 token/s。

后续的[界面刷新对照](Preview.md)使用相同的上一版内核，在 App 内测量进程页面调入和中间文本更新次数。

## 完整 App

[用上一版单独预热](matrix-app/warm.json)后，按[旧、新、新、旧](matrix-app/versions.txt)交替安装两份 Debug App。第一轮先编程，第二轮先写作归纳。每次新进程先做输出为一个词元的算术检查。预热和算术不参与测速。编程两题分别输入 61、62 个词元，各输出 256 个。写作和归纳分别输入 37、130 个词元，输出 158、256 个。输入数含对话模板。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [49.54](matrix-app/prior-code-1.json) | [52.68](matrix-app/prior-code-2.json) | 51.06 | 1.129 | 12.25 | 56.34 | 672/746 |
| 编程 | 新版 | [41.98](matrix-app/rows-code-1.json) | [39.93](matrix-app/rows-code-2.json) | 40.93 | 1.696 | 15.86 | 37.07 | 672/746 |
| 写作归纳 | 上一版 | [32.33](matrix-app/prior-writing-1.json) | [36.87](matrix-app/prior-writing-2.json) | 34.45 | 2.241 | 16.49 | 37.89 | 320/522 |
| 写作归纳 | 新版 | [29.24](matrix-app/rows-writing-1.json) | [38.51](matrix-app/rows-writing-2.json) | 33.24 | 2.106 | 16.69 | 40.36 | 320/522 |

连续输出速度为长答的可见输出间隔总数除以对应解码秒数，计时从首词到末词。未命中草稿的计算计入用时，草稿和结束符不计作可见输出。输入速度用全部输入除以总预填充时间，首词为四次长答的平均等待时间，两题总秒为每轮两道题总耗时的均值。两轮不足以区分小幅差异与系统调度、缓存状态等影响。

## 独立引擎

同一套提示在单独的模拟器进程运行，去掉 SwiftUI 和 App 事件处理。预测耗时按提案数平均，验证耗时按验证批数平均，单位均为毫秒。

| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [67.55](matrix-engine/base-code-1.json) | [67.18](matrix-engine/base-code-2.json) | 67.36 | 2.30 | 38.59 | 672/746 |
| 编程 | 新版 | [68.26](matrix-engine/all-code-1.json) | [68.87](matrix-engine/all-code-2.json) | 68.56 | 2.40 | 37.61 | 672/746 |
| 写作归纳 | 上一版 | [50.67](matrix-engine/base-chat-1.json) | [50.51](matrix-engine/base-chat-2.json) | 50.59 | 2.14 | 29.99 | 320/522 |
| 写作归纳 | 新版 | [50.80](matrix-engine/all-chat-1.json) | [47.93](matrix-engine/all-chat-2.json) | 49.32 | 2.25 | 30.71 | 320/522 |

编程合并速度提高约 1.8%，写作归纳下降约 2.5%，后者两轮方向不同。另一个未采用的方案只改变 Q4_K 权重每块 96 字节的缩放和最小值布局。[数值回归](matrix-engine/scale/checks.txt)通过，单轮编程从 [67.46](matrix-engine/scale/control-code.json) 降到 [64.54](matrix-engine/scale/q4-code.json)，写作归纳从 [50.48](matrix-engine/scale/control-chat.json) 降到 [50.31](matrix-engine/scale/q4-chat.json) token/s。

## 哪些计算可以共享

[MobiInfer 的官方分项数据](https://github.com/IPADS-SAI/Mobiinfer-Android#性能数据)中，76.7 token/s 来自骁龙 8 Elite Gen 5 的交互投机，中文代码为 58.3 token/s。使用 Hexagon NPU、Q2_K、Fast-LES-Q4_0 和 DFlash2。模拟器上沿用本地预测层，之前分别测过[提前预取与 DFlash2](Lookahead.md)以及[专家缓存与回收](Expand.md)。这里仅优化主模型验证候选时的专家计算，未测试手机 NPU、闪存调度或游戏帧率。

当多个输入在同一层选中同一专家，可以复用解码后的量化权重。下表来自[此前记录的路由](expert-routes)，剔除了算术检查。按每批、每层、每个专家计一次，再按选中它的输入行数分组。已核对当前测试的问题、输出 ID、预测和回滚分布与历史记录一致。正式计时时未记录路由，表中次数用于估计覆盖面。

| 任务 | 验证批数 | 单行 | 双行 | 三行 | 四行 | 三至四行占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 174 | 74,312 | 26,258 | 9,452 | 4,964 | 12.54% |
| 写作归纳 | 254 | 79,610 | 41,575 | 492 | 141 | 0.52% |

- [IQ1_M](../../Scripts/Native/Matrix/IQ1Matrix.h) 将两行输入交错排列，用 ARM I8MM 同时计算两个输出通道。支持[两到四行](../../Scripts/Native/Matrix/iq1m.patch)，保留有符号查表和原有的分块浮点累加顺序。
- [IQ1_S](../../Scripts/Native/Matrix/iq1s.patch) 只改变三、四行。三行时前两行使用矩阵乘，末行使用点积。保留单、双行路径。
- [IQ2_XXS](../../Scripts/Native/Matrix/iq2xxs.patch) 在门控、上投影和下投影内让两对输入共用格点解码。三行时重复第三行填充未使用的计算通道，不写入第四行。IQ2_XS 和单行计算未改动。

每个工作线程交错输入最多占用 8 KiB 临时数组，缩放另计。不改变文件格式、实际路由和模型存储大小。

## 专家回放与数值验证

[回放程序](../../Tests/ReplayExperts.cpp)读取真实 GGUF 专家权重，从各原始路由文件依次取相应宽度的前 24 批，可能包含开头算术检查。每批使用固定的合成激活，执行 40 层专家子图。先取未融合的参考输出，再分别预热两种实现。通过[测试开关](../../Tests/MatrixSwitch.c)整套切换所有 12 个专家入口，避免一个版本同时访问两份查找表。按批次奇偶交换先后顺序，每种实现对每批各测一次。计时仅包括专家图计算。

| 回放题组 | 验证行数 | 旧版中位 ms | 新版中位 ms | 同批更快 |
| --- | ---: | ---: | ---: | ---: |
| [编程](matrix-engine/code-2.txt) | 2 | 8.661 | 8.599 | 16/24 |
| [编程](matrix-engine/code-3.txt) | 3 | 12.858 | 12.402 | 10/24 |
| [编程](matrix-engine/code-4.txt) | 4 | 15.344 | 14.428 | 20/24 |
| [写作归纳](matrix-engine/chat-2.txt) | 2 | 8.319 | 8.170 | 17/24 |

每版共核对 173,015,040 个下投影 FP32 输出，逐位一致。[独立算子测试](matrix-engine/checks.txt)另核对 329,200 个输出。[长上下文](matrix-engine/steps.txt)覆盖 76 批、回滚、清空和索引预算边界，86 个输出位置共 21,355,520 个有限词表分数的[摘要](matrix-engine/digest.txt)与[对照](selection-engine/digests.txt)一致。[App 入口回归](matrix-engine/app-checks.txt)覆盖中断后重建、多轮追问和内存降档。正式测试共 24 对回答，每端 3,712 个可见词元，App 与独立引擎逐题一致。

## 200 token/s 还差多少

单独以固定三个候选运行[同一组编程题](matrix-engine/trace.json)。跳过前六张四行验证图，记录接下来 32 张图。在长上下文和专家回放后重新启动同一份程序[复测](matrix-engine/repeat.json)。两次都保留原始记录，未主动清空文件缓存。

| 采样 | 进程缺页 | 进程页面调入 | 单图中位 ms | 单图平均 ms | 稠密矩阵乘平均 ms | 专家矩阵乘平均 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [首次](matrix-engine/trace.txt) | 51,049 | 4,545 | 50.244 | 52.760 | 19.544 | 23.348 |
| [复测](matrix-engine/repeat.txt) | 50,173 | 0 | 40.093 | 42.527 | 18.303 | 13.844 |

首次采样的专家计算平均多用 9.50 ms。页面调入计数来自进程级 TASK_EVENTS_INFO，只在采样图的计算区间累加，无法区分具体文件，也不能换算实际闪存流量。两次记录有不同程度的线程等待。仅凭这一组对照无法把 App 的回退归因于调页或内核。

假设提案命中和草稿总耗时不变，忽略其余开销，单批允许的验证时间等于（输出间隔数 ÷ 200 − 总草稿秒数）÷ 验证批数。用独立引擎两轮实测数据计算如下。即使免费生成全部草稿，保留当前主模型速度和命中率，也达不到目标。

| 任务 | 输出间隔数 | 验证批数 | 草稿总秒 | 每批验证实测 ms | 每批验证预算 ms | 只计验证的 token/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 1,020 | 348 | 1.789 | 37.61 | 9.51 | 77.94 |
| 写作归纳 | 824 | 508 | 1.176 | 30.71 | 5.79 | 52.82 |

## 复测

先按[索引共享实验](Selection.md#复测)准备模型、启动 arm64 模拟器和构建前三个目录。将其路径依次记作 `$team`、`$fold`、`$sel`。将下方第一条命令输出的目录记作 `$matrix`，两次 App 构建打印的完整 .app 路径依次记作 `$prior` 和 `$current`。测试脚本最后会将实验版留在模拟器。

```bash
Scripts/check-matrix.sh "$sel"
Scripts/benchmark-verification.sh --depth "$sel" "$matrix"
Scripts/profile-verification.sh --matrix "$matrix"
Scripts/check-fold-app.sh "$team" "$fold" "$sel"
Scripts/check-fold-app.sh "$team" "$fold" "$matrix"
xcrun simctl install "${SIMULATOR_ID:-booted}" "$prior"
SIMCTL_CHILD_QWEN_BENCH_SUITE=code SIMCTL_CHILD_QWEN_BENCH_MTP=1 Scripts/benchmark-simulator.sh qwen4 repack 8 256
QWEN_ROW_DRAFT=24 QWEN_ROW_DEPTH=both Scripts/benchmark-app-rows.sh "$prior" "$current"
```

以下命令核对本页留存的原始记录。

```bash
python3 -B Tests/VerifyMatrix.py Docs/Measurements/matrix-engine Docs/Measurements/matrix-app
python3 -B -m unittest discover -s Tests -p 'Test*.py'
```
