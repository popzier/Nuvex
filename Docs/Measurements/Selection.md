# Qwen4 索引共享与专家合并

2026-12-27，在 32 GB M2 Pro 上的 iPhone 15 Pro 模拟器运行 iOS 17.2。引擎为 llama.cpp b13721，沿用原有约 12.63 GB 的 Qwen4-35B-A3B 混合量化 GGUF。主权重为 UD-IQ1_S，PLE 查找表为 Q1_0。使用 CPU 权重重排、8 个线程、温度 0、上下文 1,024。内置 MTP 每次最多提出三个候选，草稿头选取 24 个词表区间与末尾特殊词元，主模型仍计算全部 248,320 项。对照组为[上一版专家内核](Fold.md)，两组均未开启额外的专家展开缓存。

**模拟器保留新版实验 App。** 两轮合并后，编程从 47.75 提至 55.16 token/s，写作归纳从 35.79 提至 44.05 token/s。编程首轮慢于上一版，写作归纳两轮均更快。此次未触及手机，[iPhone 16 Pro 上一次长答](README.md)仍为 8.63 token/s。尚未实现单会话持续输出 200 token/s。

## 与 MobiInfer 的关系

[MobiInfer 的实现与提前预取实验](Lookahead.md)区分了专家调度、投机验证和内存回收。本轮只减少主模型验证阶段的重复计算。模拟器的[设备列表](selection-engine/devices.txt)里，Core ML 的两种枚举方式都只显示 CPU 和模拟器 GPU，无法在这里测试 Apple Neural Engine。Android 原项目使用 Hexagon 专用权重、Fast-LES 和 DFlash2，本实验没有使用这些权重或沿用其速度数字。现有[缓存回放](Compute.md)和[内存回收实验](Expand.md)也没有证明手机上可以在 10 毫秒内释放数 GB 内存。

## 完整 App

[单独预热](selection-app/warm.json)使用上一版 App，两道编程题分别为 18.64、34.24 token/s。预热与每轮开头的单词元算术检查均不计速。正式测量按[旧、新、新、旧](selection-app/versions.txt)交替安装 Debug 构建。两版第一轮先编程后写作，第二轮交换题组顺序。

每版每轮编程两题输入 61 和 62 个 token，输出各 256 个。中文写作和归纳输入 37 和 130 个，输出 158 和 256 个。输入速度按提示处理时间汇总，首词为四次长答的平均等待，两题总秒为每轮总耗时的均值。连续输出速度按全部可见输出间隔数除以相应的总解码时间，排除首词等待、未命中的草稿和结束符。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [59.16](selection-app/prior-code-1.json) | [40.02](selection-app/prior-code-2.json) | 47.75 | 1.393 | 13.47 | 45.27 | 672/746 |
| 编程 | 新版 | [54.08](selection-app/rows-code-1.json) | [56.28](selection-app/rows-code-2.json) | 55.16 | 0.989 | 11.23 | 64.41 | 672/746 |
| 写作归纳 | 上一版 | [33.29](selection-app/prior-writing-1.json) | [38.71](selection-app/prior-writing-2.json) | 35.79 | 1.541 | 14.64 | 55.42 | 320/522 |
| 写作归纳 | 新版 | [44.29](selection-app/rows-writing-1.json) | [43.80](selection-app/rows-writing-2.json) | 44.05 | 1.169 | 11.73 | 73.65 | 320/522 |

编程合并提高 15.5%，写作归纳提高 23.1%。旧版第二轮 Swift 题提示处理从 67.67 降到 21.79 token/s，解码从 58.66 降到 30.38 token/s，同轮另一题仍为 58.62 token/s。旧版在[先前的独立复测](Stream.md)中也曾达到 58.37 token/s。此次两轮不足以确认编程稳定提速。模拟器[当前动态库摘要](selection-app/installed.txt)与新版两次计时相同。

[核对程序](../../Tests/VerifySelection.py)将两版、两轮、两组独立引擎和 App 的 24 对回答逐题匹配，输入长度相同，每端 3,712 个可见输出 ID 逐项相等。各版本命中数、批次分布与回滚计数一致。[回归测试](selection-engine/app-checks.txt)还覆盖了会话复用、取消、重建和内存降档。两组任务较少，CPU 调度也会让同一版本的速度变化，不能把差值完全归于内核。

## 独立引擎与 200 token/s 目标

先分别[预热新版](selection-engine/all-chat-warm.json)和[预热上一版](selection-engine/base-chat-warm.json)，每题上限 64 个词元。正式测量时题目、输出和计时口径与 App 一致，两项任务分别按旧、新、新、旧运行。每次用新进程，独立引擎没有 SwiftUI 和 App 的取消回调。预测时间按草稿调用数平均，验证时间按主模型批数平均，包含采样和必要的回退。

| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [63.40](selection-engine/base-code-1.json) | [56.84](selection-engine/base-code-2.json) | 59.94 | 2.65 | 43.23 | 672/746 |
| 编程 | 新版 | [64.62](selection-engine/all-code-1.json) | [64.63](selection-engine/all-code-2.json) | 64.63 | 2.46 | 40.08 | 672/746 |
| 写作归纳 | 上一版 | [43.71](selection-engine/base-chat-1.json) | [48.52](selection-engine/base-chat-2.json) | 45.99 | 2.24 | 33.10 | 320/522 |
| 写作归纳 | 新版 | [47.96](selection-engine/all-chat-1.json) | [50.14](selection-engine/all-chat-2.json) | 49.03 | 2.27 | 30.88 | 320/522 |

编程合并速度提高约 7.8%，写作归纳提高约 6.6%。旧版编程第二轮下降明显，首轮新旧相差 1.22 token/s。实验没有分开测量三个图改动各自的端到端贡献。

假定命中率、草稿耗时不变且忽略其他开销，目标允许的单批验证时间等于（输出间隔数 ÷ 200 − 总草稿秒数）÷ 验证批数。下表用两轮的实测数据计算。最后一列假设草稿完全免费，保持验证耗时和输出间隔数不变，仅用于判断瓶颈。

| 新版 | 输出间隔数 | 验证批数 | 草稿总秒 | 验证实测 ms/批 | 目标预算 ms/批 | 仅计验证的 token/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 1,020 | 348 | 1.836 | 40.08 | 9.38 | 73.14 |
| 写作归纳 | 824 | 508 | 1.183 | 30.88 | 5.78 | 52.52 |

即使消除全部草稿耗时，单靠这一项也无法达到 200 token/s。继续加长候选串的代价见[七候选实验](Eight.md)。目前主要限制是主模型每批验证耗时和每批实际接受的词元数。

## 当前耗时分布

单独运行[固定三个候选的编程任务](selection-engine/trace.json)，跳过前六次四行验证，记录[接下来的 32 张计算图](selection-engine/trace.txt)。由线程 0 记录每次调度的墙钟时间，含末尾等待。以下时间为每张图的算术平均值。记录本身会影响执行，未混入前面的速度结果。

| 计算 | 调度次数 | 毫秒 | 其中末尾等待毫秒 |
| --- | ---: | ---: | ---: |
| 稠密矩阵乘 | 506 | 17.889 | 1.615 |
| 专家矩阵乘 | 80 | 14.397 | 0.382 |
| 循环层 | 30 | 2.017 | 0.092 |
| 其余 | 1,619 | 6.835 | 1.832 |
| 合计 | 2,235 | 41.139 | 3.921 |

稠密和专家矩阵乘合计占 78.5%。单图中位数为 39.417 ms。进程事件计数中有 50,163 次缺页，实际调入页数为零。此处只覆盖 Mac 模拟器上模型已经预热的验证阶段，无法据此预测 iPhone 的冷启动和内存压力表现。对当前环境，优先缩短矩阵乘耗时比继续预取更有依据。

## 三处图改动

- [QSA 索引共享](../../Scripts/Native/Selection/share.patch)只在填充后的池数不超过选择预算时生效。这份模型每池 4 个位置，最多选 2,048 个位置，即 512 个池。此时所有池都会入选。对于有限分数，CPU 两种选行实现均按池编号重排，行可见性由同一份掩码确定。因此十层可以共享首层的行号和掩码张量，索引查询从十次减到一次。共享只发生在同一张计算图内。每批重新填入索引映射与掩码，每层仍生成自己的键并写入原始和池化缓存。
- [路由专家](../../Scripts/Native/Selection/tail.patch)将八路加权与逐路累加合成一个节点。保留原 FP32 舍入和加法顺序，允许带填充的输入步幅。
- [共享专家](../../Scripts/Native/Selection/SharedExpert.h)将门控乘法与路由结果相加合成一个节点。[接入点](../../Scripts/Native/Selection/join.patch)和路由合并均限定在 1 至 8 行的小批次，禁用乘加收缩。形状不匹配时回到原实现。

三个改动限定于 arm64 模拟器、单 CPU 后端、无逐节点求值回调。只有实验构建额外链接这两个目标文件，常规 Xcode 构建和 iPhone 库不变。另试过用 Accelerate 的向量指数函数替换门控中的标量指数。[两道编程题](selection-engine/rejected-code.json)在第 103、39 个输出词元开始偏离，[中文写作和归纳](selection-engine/rejected-chat.json)在第 65、48 个开始偏离，因此没有采用。

## 长上下文与数值回归

[测试程序](../../Tests/QSABoundary.cpp)为跨越选择预算单独使用 3,072 上下文。基准和实验分别加载完整模型，按[同一批次表](selection-engine/steps.txt)执行。单独的[图检查器](../../Tests/SelectionAudit.h)直接读取计算节点，避免注册求值回调导致优化被禁用。该检查器没有编入计时程序和 App。

[实际节点记录](selection-engine/selection.txt)中，76 批有 70 批共享索引，6 批分层计算，8 批同时启用两种专家合并。每批有 10 次键投影、20 次缓存写入和 10 次 Flash Attention。前缀长 2,046 时填充到 512 池，之后加 4 个词元切换到 576 池。回滚 3 个位置，再输入一个词元到 2,048 时仍为 576 池。清空会话后回到 64 池并恢复共享。

对 86 个输出位置的 21,355,520 个 FP32 分数先检查有限性，再比较两个 85,422,080 字节的原始文件，结果逐位相同。[两份文件摘要](selection-engine/digests.txt)用于归档，重跑时临时文件会被删除。[掩码检查](../../Tests/CheckSelection.py)另覆盖 216 组输入以及 3 个超过预算后分数会改变结果的反例。[独立算子测试](../../Tests/WeightedExperts.cpp)比较了 [663,552 个输出](selection-engine/experts.txt)，包括易受计算顺序影响的输入、负零和填充布局。

## 复测

先按[线程实验](Team.md)构建并启动一台 arm64 模拟器，准备好两片本地模型。以下命令只操作模拟器。前三步各自输出的相对目录依次记作 `$team`、`$fold`、`$sel`。后两次 App 构建打印的完整 .app 路径分别记作 `$prior` 和 `$current`。

```bash
QWEN_DEPTH_TEAM=all Scripts/check-depth.sh
Scripts/check-fold.sh "$team"
Scripts/check-selection.sh "$team" "$fold"
Scripts/benchmark-verification.sh --depth "$sel/control" "$sel"
Scripts/profile-verification.sh --selection "$sel"
Scripts/check-fold-app.sh "$team" "$fold"
Scripts/check-fold-app.sh "$team" "$fold" "$sel"
xcrun simctl install "${SIMULATOR_ID:-booted}" "$prior"
SIMCTL_CHILD_QWEN_BENCH_SUITE=code SIMCTL_CHILD_QWEN_BENCH_MTP=1 Scripts/benchmark-simulator.sh qwen4 repack 8 256
QWEN_ROW_DRAFT=24 QWEN_ROW_DEPTH=both Scripts/benchmark-app-rows.sh "$prior" "$current"

# 用已保存的原始记录核对全部数值和速度
python3 -B Tests/VerifySelection.py Docs/Measurements/selection-engine Docs/Measurements/selection-app
python3 -B -m unittest discover -s Tests -p 'Test*.py'
```

交替计时脚本结束时会安装第二个构建。模拟器开启 MTP 需要在推理设置中选择 CPU 权重重排、8 线程、温度 0。普通构建的功能和配置见[项目说明](../../README.md)。
