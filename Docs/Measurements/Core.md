# Qwen4 多候选验证的投影和循环状态优化

后续[专家缓存实验](Expand.md)沿用本页的 CPU 构建，对照解码速度和回答中途释放内存的耗时。

[八线程对照](Team.md)进一步测试了每个工作线程独立发布进度、Q4_K 和 Q8_0 投影以及小算子合并。

2026-12-27，M2 Pro 32 GB，iOS 17.2 arm64 模拟器。沿用本地 Qwen4-35B-A3B 两个量化 GGUF 分片（合计 12.63 GB）、llama.cpp b13721、CPU 权重重排、8 线程、温度 0、上下文 1024。这里的改动仅作用于模拟器多候选实验构建，保留 GGUF 原精度、主模型全部词表和每个位置的八个实际专家。本轮没有更新 iPhone。

## 完整 App

上版是[专家分块测试](ExpertTiles.md)的新版，构建校验值相同。先在上版做一次[编程预热](core-app/warm.json)，再按[旧、新、新、旧](core-app/versions.txt)交替安装两个 Debug 构建，第二轮反转两个题组的先后顺序。每组单独启动，先做算术，再做两道长答。两版都用 24 个区间和最多三个动态候选。所有 24 条正式记录都与普通解码核对了题面、输入数量、回答与逐个采样 ID，另核对两版候选数量、命中、批次和回退分布。

每轮编程两题输入 61 和 62 个词元，输出各 256 个。写作归纳输入 37 和 130 个，输出 158 和 256 个。两轮合并速度为长答的可见输出间隔数除以对应秒数，排除每题首个词元和结束符。输入按无缓存提示处理时间计算。首词时间取每题均值，两题总时长取每轮均值。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [56.57](core-app/prior-code-1.json) | [38.44](core-app/prior-code-2.json) | 45.77 | 1.461 | 14.07 | 43.10 | 672/746 |
| 编程 | 新版 | [58.83](core-app/rows-code-1.json) | [48.65](core-app/rows-code-2.json) | 53.26 | 0.992 | 11.56 | 64.23 | 672/746 |
| 写作归纳 | 上一版 | [29.59](core-app/prior-writing-1.json) | [30.17](core-app/prior-writing-2.json) | 29.88 | 2.088 | 18.02 | 40.71 | 320/522 |
| 写作归纳 | 新版 | [41.95](core-app/rows-writing-1.json) | [39.71](core-app/rows-writing-2.json) | 40.80 | 1.258 | 12.65 | 68.34 | 320/522 |

新版两轮都高于同轮旧版。上版编程第二轮从 56.57 降至 38.44，且写作归纳的两次数据都低于[上一批同一二进制的实测](ExpertTiles.md#完整-app)。新版的合并速度也略低于上一批测得的 55.32 和 41.65。提示处理的差距很大，系统文件缓存和调度未受控，因此还不能推断出稳定的端到端提速。

## 独立引擎对照

使用 [动态三候选](Depth.md)，先用 64 个词元上限各预热一次，随后分开启动进程，按旧、新、新、旧的顺序各跑两轮。算术题只用作校验。以下两组长答分别每轮产生 510 和 412 个连续解码间隔。输出速度不含第一词等待和结束符。核对了新旧版本的每个可见词元 ID、草稿区间数、各个位置的提案、命中、主模型验证次数和回退分布。

| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [60.04](core-engine/base-code-1.json) | [61.55](core-engine/base-code-2.json) | 60.79 | 2.57 | 42.70 | 672/746 |
| 编程 | 新版 | [60.48](core-engine/all-code-1.json) | [62.78](core-engine/all-code-2.json) | 61.61 | 2.58 | 42.05 | 672/746 |
| 写作归纳 | 上一版 | [45.83](core-engine/base-chat-1.json) | [46.00](core-engine/base-chat-2.json) | 45.92 | 2.31 | 33.09 | 320/522 |
| 写作归纳 | 新版 | [45.44](core-engine/all-chat-1.json) | [45.46](core-engine/all-chat-2.json) | 45.45 | 2.43 | 33.33 | 320/522 |

编程两轮分别快 0.44 和 1.23 token/s，合并约快 1.3%。写作归纳两轮分别慢 0.39 和 0.54 token/s，合并约慢 1.0%。这种小差值需要更多轮次才能区分稳定差异和运行波动。

## 主模型的四行计算图

另用固定三个候选的编程任务测量节点。每次取一个当前词元和三个候选，跳过前六张符合条件的图，记录接下来 32 张。对照[上版输出](core-engine/old.json)及[新版输出](core-engine/new.json)，两版与普通贪心解码的可见 ID 逐个一致，提案与回退直方图也一致。比较[上版记录](core-engine/old.txt)和[新版记录](core-engine/new.txt)的 2,722 个节点编号、运算类型、源张量和形状。各节点耗时取均值，包含同步。末尾等待是线程 0 在节点完成前等待其他线程的时间，已计入各节点。

| 四行验证耗时，毫秒 | 上一版 | 新版 |
| --- | ---: | ---: |
| Q5_K 投影 | 5.114 | 4.050 |
| BF16 投影 | 2.592 | 1.528 |
| 循环层 | 2.669 | 2.146 |
| Q4_K 投影 | 10.546 | 9.990 |
| Q8_0 投影 | 2.595 | 2.397 |
| FP32 投影 | 1.331 | 1.166 |
| 专家运算 | 16.232 | 15.300 |
| 其余节点 | 9.417 | 8.402 |
| 整图平均 | 50.497 | 44.980 |
| 其中线程 0 末尾等待 | 9.458 | 6.103 |
| 整图中位数 | 47.704 | 41.683 |

另开进程进行[真实计算图路径检查](core-engine/coverage.txt)，[输出 ID](core-engine/coverage.json)和验证批次仍与上表一致。32 张图中的 704 次 BF16 投影均复用了扩展后的输入，不能据此排除个别权重行的回退。960 次循环层计算都跳过了临时状态的末次写入，合计省去 1,920 MiB 的逻辑写入量。这个数字不代表常驻内存或实际主存流量。此轮额外计数的时间不参与上表。

三项直接修改的运算合计从 10.375 降至 7.724 毫秒，单图均值差为 2.651 毫秒。未直接修改的 Q4_K 和专家等路径也变快了。线程 0 的等待明显减少，两轮实测调入页数分别为 0 和 3，不能把整图的差距全部归于新代码。这组实验只覆盖四行，动态预测还包含大量双行批次。独立引擎与 App 的动态预测结果应单独看。

## 哪些计算变了

- [Q5_K 投影](../../Scripts/Native/Depth/PackedQ5.h)将两条相邻输入交错后交给 ARM I8MM，在原生排列中完成累加，最后再整理输出。两个输入共用一次权重解包，四行同时处理两对输入。三行时最后一个输入复制到未使用的通道，写回三行。保留每 64 个值一次的偏置校正。支持最大 8,192 维的连续输入，超过范围退回原实现。
- [浮点投影](../../Scripts/Native/Depth/FloatCore.h)增加三行 FP32 路由。对于两至四行 BF16 投影，八个线程使用计算图已有的工作区，将量化后的激活各扩展一次。四行最多需要 81,952 字节的工作区，含 BF16 原值和八个标志位。空间不够或不满足对齐要求时，按原精度路径计算。
- [数值范围检查](../../Scripts/Native/Depth/ExactProjection.h)要求非零激活的绝对值在 [2⁻⁶³, 2⁶²)，非零权重在 [2⁻⁶³, 2⁶⁵)。两个 BF16 有效数相乘最多 16 位，非零乘积在正常 FP32 范围内。此时 FP64 乘加与先做 FP32 乘法再按相同顺序用 FP64 归约等价。激活越界使整批回退，权重越界则只重算相应输出行。
- [循环状态](../../Scripts/Native/Depth/DeltaMulti.h)在已通过融合检查的短批次中，只将此前被主模型确认的前缀提交到持久状态。只有[分数视图等约束](../../Scripts/Native/Depth/guard.patch)都成立，且临时状态唯一消费者为已融合的复制节点时，才省去一次每层 2 MiB 的末次写入。30 层都命中时合计少写 60 MiB。计算图预分配空间和模型占用不随之减少。
- 另外测试了对多路门控中的指数函数做批处理。对 65,536 个随机输入，系统向量指数与原逐个调用函数得出的 sigmoid 有 3,537 个值不同。本次保留原函数。

## 正确性检查

[三候选构建](core-engine/finalcheck.txt)、[扩展窗口构建](core-engine/wide.txt)及[旧计算路径](core-engine/control.txt)均通过模拟器检查。三候选版本的重点检查包括以下几项。

- [Q5_K](../../Tests/MultiQ5.cpp)核对 1,240,128 个结果及行间填充，另有 648 次混合量化重排计算图检查。对照使用上游单行计算。
- [BF16 边界和路由](../../Tests/ExactProjection.cpp)对激活和权重分别遍历了 65,536 种 BF16 位模式，还核对 9,216 个 BF16 投影结果和 2,304 个 FP32 路由结果。另有[计算图测试](../../Tests/SmallOps.cpp)验证 87,168 个结果，显式覆盖可用空间、激活超范围、权重超范围与工作区尾部。
- [循环层](../../Tests/DeltaState.cpp)在 323 次图运行中逐位核对 238,231,552 个 FP32 值，检查临时状态只有一个消费者、额外导出、别名和保留前缀长度等情况。[逐步回滚](../../Tests/DeltaMulti.cpp)另测 364 种情况，扩展窗口下为 508 种。
- [App 引擎回归](core-engine/regression.txt)使用原始权重。128 个编程输出中包含 17 批三候选，并触发一次双词元回退。另检查追问、停止后重建和内存降档。回归的计时不参与速度对照。

另对[七候选编程回归](core-engine/seven.json)的 513 个可见词元逐个核对。输出与普通解码一致，验证宽度、命中和回退分布均与[此前的七候选记录](tiles-wide/code-dynamic7-1.json)一致。这项回归只运行一次，未用于选择 App 的候选数量。

## 按近期命中情况调整分差

独立的[模拟器测试程序](../../Tests/SimulatorMTP.swift)增加 `feedback`，最多三个候选。原有规则需要最近 16 批中至少 13 个首候选被接受，并且本次草稿第一名比第二名的分数高至少 3，才继续向前预测。实验规则只根据本次回答之前各批的首候选命中情况调节分差阈值。最近 16 批中至少 12 次命中时阈值为 2，否则开始阶段阈值为 3，满 16 批后阈值为 6。两种规则都由主模型逐个确认，草稿模型无法直接输出答案。

选择阈值时参考过[逐位置探测](draft-survey/estimates.txt)的编程和写作归纳记录，因此另加两道没有参与选择的新题，一道按格式组织早餐计划，一道写社区图书馆排队试验方案。各组预先确定顺序为原规则、实验规则、实验规则、原规则。每轮另有一道算术对照，只有两道长答进入速度计算。

| 任务 | 预测规则 | 第一轮 | 第二轮 | 合并 token/s | 每轮验证批次 | 每轮命中 | 每轮三候选批次 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 原规则 | [62.93](core-gaps/code-dynamic-1.json) | [62.74](core-gaps/code-dynamic-2.json) | 62.83 | 174 | 336/373 | 84 |
| 编程 | 按命中调整分差 | [62.01](core-gaps/code-feedback-1.json) | [63.38](core-gaps/code-feedback-2.json) | 62.69 | 159 | 351/399 | 108 |
| 写作归纳 | 原规则 | [45.05](core-gaps/chat-dynamic-1.json) | [45.72](core-gaps/chat-dynamic-2.json) | 45.38 | 254 | 160/261 | 3 |
| 写作归纳 | 按命中调整分差 | [46.90](core-gaps/chat-feedback-1.json) | [45.34](core-gaps/chat-feedback-2.json) | 46.11 | 230 | 184/302 | 24 |
| 新题 | 原规则 | [53.61](core-gaps/mixed-dynamic-1.json) | [54.87](core-gaps/mixed-dynamic-2.json) | 54.24 | 238 | 272/348 | 52 |
| 新题 | 按命中调整分差 | [56.57](core-gaps/mixed-feedback-1.json) | [55.50](core-gaps/mixed-feedback-2.json) | 56.03 | 203 | 307/390 | 79 |

[新题普通解码](core-gaps/mixed-baseline-1.json)两道长答分别输入 60、64 个词元，输出均达到 256 上限。实验规则比原规则少了 35 批验证，额外生成 42 个草稿词元。新题两轮均较快，合并提高约 3.3%。编程合并略慢，写作归纳一轮快一轮慢。三组都与普通解码逐个核对了可见词元 ID，未评估答案的语义质量或被截断的 JSON 能否解析。新规则仍限独立程序，模拟器 App 沿用原预测规则。

## 还需要节省多少时间

本次新版独立引擎在动态三候选下，两轮编程共 1,020 个解码间隔，其中草稿用 1.923 秒，主模型验证用 14.633 秒。若命中和批次保持不变，达到 200 token/s 的时间预算为 5.10 秒，348 批验证平均只能用 9.13 毫秒，当前平均用 42.05 毫秒。即使消除全部草稿开销，保持本轮验证耗时也只能达到约 69.7 token/s。这个估计针对本轮的批次和输入，没有给其他引擎或手机设定上限。

## 复现方法

需要已启动的 arm64 模拟器、启用 I8MM 的模拟器静态库和已校验的本地模型。多个设备同时启动时，用环境变量 `SIMULATOR_ID` 指定模拟器。以下命令生成两个隔离构建，独立程序不替换已安装的 App。首行可在已有匹配库和源码时略过。

```bash
set -eo pipefail
Scripts/build-llama.sh iphonesimulator
old=$(QWEN_DEPTH_CORE=0 Scripts/check-depth.sh | tee /dev/stderr | tail -1 | awk '{print $NF}')
new=$(Scripts/check-depth.sh | tee /dev/stderr | tail -1 | awk '{print $NF}')
Scripts/check-depth-engine.sh "$new"
Scripts/profile-verification.sh --depth "$old"
Scripts/profile-verification.sh --depth "$new"
Scripts/benchmark-verification.sh --depth "$old" "$new"
Scripts/benchmark-gaps.sh "$new"
Scripts/check-depth.sh --wide
```

以下步骤会在模拟器中交替安装两个 Debug 构建，最后保留新版。模拟器容器中需已导入 Qwen4。上版的编程预热不计入后续汇总。

```bash
Scripts/build-depth-app.sh "$old"
Scripts/build-depth-app.sh "$new"
app=DD/Build/Products/Debug-iphonesimulator/Nuvex.app
xcrun simctl install "${SIMULATOR_ID:-booted}" "$old/$app"
SIMCTL_CHILD_QWEN_BENCH_SUITE=code SIMCTL_CHILD_QWEN_BENCH_MTP=1 Scripts/benchmark-simulator.sh qwen4 repack 8 256
QWEN_ROW_DRAFT=24 QWEN_ROW_DEPTH=both Scripts/benchmark-app-rows.sh "$old/$app" "$new/$app"
```

核对已归档的数据可直接运行以下命令。

```bash
python3 -B Tests/VerifyRowKernels.py --app-depth-kernels Docs/Measurements/core-app
python3 -B Tests/VerifyRowKernels.py --target-depth Docs/Measurements/core-engine
python3 -B Tests/VerifyCore.py Docs/Measurements/core-engine
python3 -B Tests/VerifyGaps.py Docs/Measurements/core-gaps
```
