# Qwen4-35B-A3B 模拟器性能

在 32 GB 的 M2 Pro Mac 上，使用 iOS 17.2 的 iPhone 15 Pro 模拟器和「Nuvex」Debug 构建。引擎是为 arm64 模拟器静态编译的 llama.cpp b13721。与[真机测量](README.md)使用相同的两个 GGUF 文件。计算在 Mac 上进行，这些数据不能推算 iPhone 16 Pro 的速度。

当前模拟器库在下面的融合版本上增加了循环层直接写回、批量专家计算及 IQ2 内核。[新旧 App 交错测试与双行验证](State.md)单独记录。复现下方单词元融合版本时使用 `QWEN_SIM_STATE=0 Scripts/build-llama.sh iphonesimulator`，运行 `Scripts/check-simulator.sh` 时也设置 `QWEN_SIM_STATE=0`。

模拟器中的单步 MTP 已可在设置中手动启用。详见[主模型双行验证和线程调度](Verification.md)、[动态草稿词表的四轮对照](DraftHead.md)、[预测层权重映射与内存](MappedMTP.md)和[预测与主模型验证的实现](AppMTP.md)。

[多候选实验版](Linear.md)用分差选择草稿长度，在编程和写作归纳上分别测得 56.21 和 46.22 token/s。测试使用完整模拟器 App、CPU 权重重排、8 线程、温度 0 和 MTP。该实验版需要按报告里的脚本构建。

## 专家融合和量化内核

2026-12-27 的模拟器默认库新增三处优化。它们保留现有权重格式、完整词表和每层 8 个专家。独立的[跨层预取和 DFlash2 实验](Lookahead.md)不在默认库内。

- [专家投影](../../Scripts/Native/GateUp.h)在单词元图上共享 gate 和 up 的输入量化，按 64 个输出分块，紧接着算 SwiGLU。检查形状、布局和其他消费者，不能融合时保留原图。
- [IQ1_S](../../Scripts/Native/IQ1S.h) 和 [IQ1_M](../../Scripts/Native/IQ1M.h) 共享一次初始化的 32 KiB 有符号查找表，以 NEON 整数点积替代每次解码时的重复展开。
- [稠密层](../../Scripts/Native/dense.patch)仅对匹配的 8 线程单行 CPU 重排矩阵按量化块并行处理输入，小矩阵静态划分输出，大矩阵动态分工。

[IQ1_S](../../Tests/IQ1S.cpp) 和 [IQ1_M](../../Tests/IQ1M.cpp) 各 129,024 行逐位通过。[稠密层测试](../../Tests/DenseRepack.cpp)的 162 次图执行有 861,792 个 FP32 输出通过。[专家测试](../../Tests/GateUp.cpp)的 36 次执行包含 9 次实际融合，比较了 294,912 个 FP32 值，覆盖不适用时的回退路径。

同一时段用独立模拟器程序测三项改动的合并效果。每轮贪心生成，三题可见 token 为 1、158、256，逐个 ID 相同。每轮合并速率用后两题的 412 个间隔除以连续输出耗时。顺序为原版、新版、另一组实验，再逆序运行一轮。

| 独立程序 | 第 1 轮 | 第 2 轮 | 两轮合并 token/s |
| --- | ---: | ---: | ---: |
| 上一版，含单行 Q5_K | [27.16](sim-fusion-256-original-1.json) | [27.96](sim-fusion-256-original-2.json) | 27.56 |
| 以上三处优化 | [32.54](sim-fusion-256-main-1.json) | [32.55](sim-fusion-256-main-2.json) | 32.54 |

独立程序合并速率提升约 18.1%。以下另测实际应用。首次安装后启动单列，接着三次重启的中位数为输入 **71.58 token/s**，输出 **29.31 token/s**。前一次测试的长答中位数为 28.28 token/s，两组 App 记录不在同一时段，不能把差距全部归因于内核。

| App 运行 | 输入 token/s | 写作 token/s | 归纳 token/s | 合并输出 token/s | 首题首 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| [重装后首轮](sim-fusion-app-1.json) | 13.65 | 13.30 | 24.96 | 18.71 | 10.42 秒 |
| [再启动 1](sim-fusion-app-2.json) | 74.80 | 31.67 | 27.89 | 29.21 | 1.36 秒 |
| [再启动 2](sim-fusion-app-3.json) | 71.58 | 29.10 | 29.45 | 29.31 | 1.42 秒 |
| [再启动 3](sim-fusion-app-4.json) | 68.63 | 32.32 | 31.03 | 31.51 | 1.36 秒 |
| [聊天，固定种子](sim-fusion-app-chat.json) | 63.20 | 28.06 | 25.93 | 26.95 | 1.42 秒 |

每轮长答 417 个采样 ID 和温度 0.7、种子 7319 的聊天 130 个采样 ID 均与上版一致，包括结束符。用以下命令核对，需重建上一版时用 `QWEN_SIM_FUSION=0 Scripts/build-llama.sh iphonesimulator`。用该版本做内核测试时也应给 `Scripts/check-simulator.sh` 传入同一环境变量。

```bash
d=Docs/Measurements
python3 Scripts/metrics.py --sampling "$d"/sim-fusion-app-[234].json
python3 Tests/CompareAnswers.py --tokens "$d/sim-q5-app-2.json" "$d"/sim-fusion-app-[1234].json
python3 Tests/CompareAnswers.py --tokens "$d/sim-q5-app-chat.json" "$d/sim-fusion-app-chat.json"
for i in 1 2; do
    python3 Tests/CompareMTP.py --ordinary "$d/sim-fusion-256-original-$i.json" "$d/sim-fusion-256-main-$i.json"
done
```

## 单行 Q5_K 矩阵乘

模拟器默认启用[单行 Q5_K 内核](../../Scripts/Native/SingleQ5.h)。它用 ARM NEON 点积处理重排过的 Q5_K 权重，沿用原有缩放系数和浮点乘加顺序。整数点积先用带符号的权重值，再用 32 位整数补回偏移。该步骤不会改写或重新量化 GGUF。真机库未改。

[逐位对照](../../Tests/SingleQ5.cpp)通过了 96,256 个输出。2048 个输入，256、2048 和 32768 列时，单线程每个 8×256 块由约 64–66 ns 降到 49–51 ns。以下整模型对照使用独立 iOS 模拟器进程，关闭多 token 预测，8 线程，贪心解码。上限 256，每次算术、写作和归纳都输出 1、158、256 个可见 token，逐个 ID 一致。

| 独立程序 | 第 1 轮 | 第 2 轮 | 824 个间隔合并速率 |
| --- | ---: | ---: | ---: |
| 原始 Q5_K | [28.96](sim-q5-256-original-1.json) | [31.28](sim-q5-256-original-2.json) | 30.07 token/s |
| 新单行 Q5_K | [30.79](sim-q5-256-single-1.json) | [31.69](sim-q5-256-single-2.json) | 31.23 token/s |

运行顺序为新、原、原、新。合并速率提高约 3.9%，样本较少，不能外推到真机或所有聊天。该对照只替换了静态库中的矩阵计算对象，不包含 SwiftUI。多步预测仍只在[单独的模拟器实验](MTP.md)中使用。

可用以下命令核对保存的测量。要重建上一版库，运行 `QWEN_SIM_FUSION=0 QWEN_SIM_Q5=0 Scripts/build-llama.sh iphonesimulator`。恢复当前库时去掉该环境变量。改变库后需要重新编译应用或独立测试程序。

```bash
d=Docs/Measurements
for i in 1 2; do
    python3 Tests/CompareMTP.py --ordinary "$d/sim-q5-256-original-$i.json" "$d/sim-q5-256-single-$i.json"
done
```

### 新库接入 App 后的实测

同一模拟器重装 Debug 应用，启动时直接读取已有分片。长答用温度 0、上限 256；聊天用温度 0.7、上限 64、种子 7319。首轮单列。三轮再次启动的长答合并输出中位数为 **28.28 token/s**。这些是安装后的回归测试，和下方早期测量的时间、文件缓存状态不同。单独评估 Q5_K 改动请看上面的同期对照。

| 运行 | 输入 token/s | 写作 token/s | 归纳 token/s | 合并输出 token/s | 首题首 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| [长答，重装后首轮](sim-q5-app-1.json) | 14.78 | 15.01 | 21.56 | 18.49 | 10.13 秒 |
| [长答，再启动 1](sim-q5-app-2.json) | 62.83 | 23.83 | 23.31 | 23.51 | 1.44 秒 |
| [长答，再启动 2](sim-q5-app-3.json) | 66.01 | 28.26 | 28.29 | 28.28 | 1.48 秒 |
| [长答，再启动 3](sim-q5-app-4.json) | 61.47 | 28.47 | 28.20 | 28.30 | 1.47 秒 |
| [聊天，固定种子](sim-q5-app-chat.json) | 65.96 | 26.27 | 26.78 | 26.52 | 3.38 秒 |

每轮长答的 417 个采样 ID 和聊天的 130 个采样 ID 分别与各自基准一致，包含结束符。长答三题的总输入为 38、37、130，输出为 1、158、256。合并输出只统计后两题从首个至最后一个可见词元的间隔。聊天在第 2 份与第 3 份长答记录之间运行。

```bash
d=Docs/Measurements
python3 Tests/CompareAnswers.py --tokens "$d/sim-decode-new-1.json" "$d"/sim-q5-app-[1234].json
python3 Tests/CompareAnswers.py --tokens "$d/sim-chat-old-1.json" "$d/sim-q5-app-chat.json"
python3 Scripts/metrics.py --sampling "$d"/sim-q5-app-[234].json
```

## 单行矩阵乘、专家求和和采样

长回答合并输出中位数从 **25.04 提升到 28.59 token/s**，约高 14.2%。三道题合计耗时的中位数从 20.61 秒降到 18.53 秒。对照组最快的一轮达到 28.62 token/s，范围有重叠。三轮不足以证明日常使用始终能取得同样幅度的提升。单会话 200 token/s 的目标仍未达到。

**这组实验的日常聊天设置**使用温度 0.7。固定种子、上限 64 的[重装后首次测试](sim-decode-chat.json)首题首 token 延迟 13.19 秒，其中准备 4.46 秒、输入预填充 8.73 秒。写作与归纳合并输出为 13.98 token/s。[再次启动](sim-decode-chat-warm.json)首题等待 1.66 秒，合并输出 23.42 token/s。两次输出均与原采样器的 130 个采样 ID 逐个相同。这两轮单独记录，未计入下方温度 0 的长答对照。

| 上限 256，温度 0 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 合并输出中位数 | 输入中位数 | 归纳首 token 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 对照版 | [24.13](sim-decode-control-1.json) | [25.04](sim-decode-control-2.json) | [28.62](sim-decode-control-3.json) | 25.04 token/s | 67.10 token/s | 1.90 秒 |
| 优化版 | [27.14](sim-decode-new-1.json) | [28.76](sim-decode-new-2.json) | [28.59](sim-decode-new-3.json) | 28.59 token/s | 63.74 token/s | 1.88 秒 |

两组都使用 8 线程、权重重排、线程池以及前一阶段的点积改动。顺序为对照、优化、优化、对照、对照、优化。上下文 1024，微批次 32。保留预热的系统文件缓存，每轮重启应用。三题分别生成 1、158、256 个可见输出 token。写作和归纳的合并速度按 412 个词元间隔除以两段解码用时之和计算。六轮的答案、计数和 417 个采样 ID 均与首轮对照一致。其中两个 ID 为结束符，不计入输出速度。仅在模拟器 Debug 测速时采集 ID。

- [单行 Q4_K](../../Scripts/Native/SingleQ4.h)用 NEON 同时解包两组缩放和偏移，保持浮点运算顺序。独立测试对 96256 个输出与原版进行逐位核对。2048 个输入、256 至 32768 列的单线程测试中，每个 8×256 块从约 37 纳秒降至 33 纳秒。
- [专家求和](../../Scripts/Native/MoeSum.h)保留原始乘权与加法顺序。每层 7 次加法共用一个节点，40 层减少 240 次同步。仅在单 CPU 后端处理 Qwen4 的单 token 和 8 个 F32 专家结果时启用。独立测试的 68640 个值与原顺序逐位一致。
- [采样](../../Scripts/Native/Sampling.cpp)在贪心解码时直接从模型得分中找出最高分，并保留首个并列最高分。聊天时，对本次回答中出现过的词元各减 1.5 分，再筛选候选。用 20 组前缀的组内最高分取最小值作为阈值，前缀里至少已有 20 个分数不低于它。只排除后面严格低于阈值的候选，保持原顺序，后续使用原版 top-k、top-p、温度与随机采样链。

### 单独比较聊天温度 0.7 的采样器

以下六轮均在加入单行矩阵乘与专家求和改动之前运行。固定种子 7319，回复上限 64。每轮的 130 个采样 ID 逐个一致，含算术题的结束符。采样时间为三题采样总时间除以采样次数，再取三轮中位数。采样器节省的时间仅占完整解码的一部分。

| 采样器 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 输出中位数 | 每次采样中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama.cpp 原版 | [25.45](sim-chat-old-1.json) | [21.67](sim-chat-old-2.json) | [26.80](sim-chat-old-3.json) | 25.45 token/s | 0.613 毫秒 |
| 优化版 | [26.84](sim-chat-new-1.json) | [28.01](sim-chat-new-2.json) | [20.65](sim-chat-new-3.json) | 26.84 token/s | 0.130 毫秒 |

```bash
d=Docs/Measurements
python3 Tests/CompareAnswers.py --tokens "$d"/sim-decode-control-1.json "$d"/sim-decode-{control,new}-[123].json
python3 Tests/CompareAnswers.py --tokens "$d"/sim-chat-old-1.json "$d"/sim-chat-{old,new}-[123].json
for group in decode-control decode-new chat-old chat-new; do
    python3 Scripts/metrics.py --sampling "$d"/sim-"$group"-[123].json
done
```

在新一轮模拟器测试中，下面几条命令分别构建对照版与优化版。第二轮前另存 `.build/sim-qwen4-repack-8-max256.json`。在已有分片的模拟器中，`Scripts/simulator.sh` 只重装 App。

```bash
QWEN_SIM_DECODE=0 Scripts/build-llama.sh iphonesimulator
Scripts/simulator.sh
SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER=1 Scripts/benchmark-simulator.sh qwen4 repack 8 256
QWEN_SIM_FUSION=0 QWEN_SIM_Q5=0 Scripts/build-llama.sh iphonesimulator
Scripts/simulator.sh
Scripts/benchmark-simulator.sh qwen4 repack 8 256
```

### 专家调度

Qwen4 每层有 256 个专家，每步使用其中 8 个。此前的计算路径先建立所有专家的分发表，各线程再寻找非空的任务。[模拟器调度补丁](../../Scripts/Native/queue.patch)只给被选中的 8 个位置分配工作。线程先共享量化后的输入，再从同一队列按块领取输出行。批量输入、权重带额外缩放或不符合当前 GGUF 矩阵形状的情况仍走原路径。

为了分辨约一毫秒的差别，另用模拟器内的独立程序，在同一回答的不同解码步交替选择原实现与三种分块数。每步测量工作线程 0 经过全部 120 次专家矩阵运算的时间，包括等待其他线程完成。计算图耗时不含采样、输出文本处理或 UI。各方案处理不同位置的 token，选中的专家和缓存状态可能不同。每个进程输出的 415 个 token ID 均与同题的普通解码基准相同。

| 对照组 | 每个专家的分块数 | 步数 | 专家平均耗时 | 计算图平均耗时 |
| --- | --- | ---: | ---: | ---: |
| 较多分块 | 原版 | 202 | 9.291 ms | 33.866 ms |
| 较多分块 | 8 | 202 | 7.816 ms | 32.059 ms |
| 较多分块 | 16 | 204 | 8.367 ms | 32.958 ms |
| 较多分块 | 32 | 202 | 9.057 ms | 33.534 ms |
| 较少分块 | 原版 | 202 | 9.456 ms | 33.100 ms |
| 较少分块 | 2 | 202 | 7.995 ms | 31.968 ms |
| 较少分块 | 4 | 204 | 7.969 ms | 31.935 ms |
| 较少分块 | 8 | 202 | 8.096 ms | 32.242 ms |

[逐步计时](sim-expert-queue.csv)保留首轮试跑及两组各两次复测。表中汇总各组的两次复测，每次去掉前 12 个样本，分块数 0 表示原版。[统计脚本](../../Scripts/expert-metrics.py)列出各轮中位数。每步 120 个矩阵运算，分别由 40 层的门控、上投影和下投影组成。使用 `Scripts/check-simulator.sh` 可测试真实模拟器库。它会对照原始采样链，并以 1、2、3、4、6、7、8 线程和四种专家量化类型核对 573440 个输出值。

**默认配置保留 llama.cpp 的专家调度。** 在 App 里依次复测上限为 256 的长回答，按连续输出速度取三轮中位数。未使用队列的同版本为 28.59 token/s，4 块和 8 块均未超过这一数值。独立程序里缩短专家运算时间的效果，尚未在 App 中表现出稳定的整体优势。三组结果有重叠，测试顺序、主机负载和文件缓存均可能影响比较。

| 每专家分块数 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 输出中位数 | 输入中位数 | 归纳首 token 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | [24.34](sim-queue-long-1.json) | [27.96](sim-queue-long-2.json) | [27.33](sim-queue-long-3.json) | 27.33 token/s | 65.06 token/s | 1.92 秒 |
| 4 | [28.40](sim-queue4-long-1.json) | [28.06](sim-queue4-long-2.json) | [27.42](sim-queue4-long-3.json) | 28.06 token/s | 61.21 token/s | 2.02 秒 |

另用固定种子和温度 0.7 测了上限 64 的短回答。[8 块的重装后首轮](sim-queue-chat.json)首题首 token 用时 9.57 秒。[4 块的预热后单轮](sim-queue4-chat.json)首题首 token 用时 1.42 秒。两次测试顺序不同，只用于验证相同温度下的采样 ID，不用于判断启动性能。6 次长测和 2 次短测均通过逐 ID 检查。

可用 `QWEN_SIM_STATE=0 QWEN_SIM_QUEUE=1 Scripts/build-llama.sh iphonesimulator` 编译 4 块的实验版本，运行 `Scripts/check-simulator.sh` 检查，再运行 `Scripts/simulator.sh` 安装。要恢复默认版，去掉该环境变量重编并安装。

## 第一轮点积和线程池优化

本轮保留 llama.cpp 的图执行、分词和采样，在 ARM CPU 上改写 BF16、IQ1_S、IQ2_XXS 点积，复用同一上下文的工作线程。短回答输出速度中位数提高 **21.4%**，长回答提高 **17.8%**。单会话持续输出仍低于目标 200 token/s。尚未把这些改动部署到手机。

另用独立模拟器程序做了[单步多 token 预测和双位置计算实验](MTP.md)。下表只统计聊天 App 自身的普通解码。

| 回复上限和实现 | 输入 token/s | 写作 token/s | 归纳 token/s | 合并输出 token/s | 归纳首 token | 三题总时长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64，改动前 | 48.18 | 22.75 | 20.45 | 20.97 | 2.72 秒 | 11.17 秒 |
| 64，改动后 | 63.25 | 22.93 | 26.24 | **25.46** | 1.96 秒 | 9.13 秒 |
| 256，改动前 | 48.69 | 23.90 | 22.15 | 21.19 | 2.70 秒 | 24.60 秒 |
| 256，改动后 | 65.53 | 26.94 | 25.88 | **24.96** | 1.91 秒 | 20.48 秒 |

两组均使用 CPU 权重重排、8 线程、贪心采样、1024 上下文、32 词元微批次。每个长度按旧、新、新、旧、旧、新的顺序重启 App 实测。对照组关闭线程池复用并使用改动前的库。每列独立取三轮中位数。输入栏合并三题预填充用时。合并输出栏只计写作、归纳从首个到最后一个 token 的间隔，短组共 126 个间隔，长组共 412 个间隔。未计入模型加载、提示预填充和单 token 的算术回答。

| 测试组 | 第 1 轮 | 第 2 轮 | 第 3 轮 |
| --- | ---: | ---: | ---: |
| 64，改动前 | [21.54](sim-native-old-1.json) | [19.73](sim-native-old-2.json) | [20.97](sim-native-old-3.json) |
| 64，改动后 | [25.46](sim-native-new-1.json) | [25.52](sim-native-new-2.json) | [23.63](sim-native-new-3.json) |
| 256，改动前 | [21.19](sim-native-long-old-1.json) | [24.53](sim-native-long-old-2.json) | [21.17](sim-native-long-old-3.json) |
| 256，改动后 | [26.27](sim-native-long-new-1.json) | [24.96](sim-native-long-new-2.json) | [24.84](sim-native-long-new-3.json) |

另有一轮[先做的长答试跑](sim-native-new-long.json)为 20.95 token/s，只有优化版，未并入配对复测。Mac 的其他负载和系统文件缓存会影响单次结果。36 条配对测试记录的回答文本、输入正文、总输入、缓存和输出 token 数均与对应长度的既有基准一致。三个问题总输入分别为 38、37、130 个 token。长组输出分别为 1、158、256 个 token，写作自然结束，归纳触及上限。

[BF16 计算](../../Scripts/Native/BF16Dot.h)用 FP32 乘法和分组 FP64 累加。4608 组测试通过容差校验，求和顺序有变化，不能保证所有输入都逐位相同。[两种专家量化点积](../../Scripts/Native/ExpertDot.h)各通过 20032 组标量参考逐块比对。[线程池](../../Backends/LlamaCpp/Apple/LlamaCppBackend.swift)复用到该上下文被释放或线程数变化为止。上述实现只在模拟器启用。

### 重装后首次提问与再次启动

最终回归检查另测了两轮相同的 64 token 上限任务。[重装后的首次提问](sim-native-relaunch-1.json)等待首个 token 共 10.34 秒，其中准备阶段 3.52 秒、处理 38 个输入 token 约 6.82 秒。写作和归纳合并输出为 12.25 token/s。[再次启动](sim-native-relaunch-2.json)的首题首 token 用时 1.41 秒，合并输出 28.49 token/s。两次均校验通过。这两轮未控制系统缓存状态，也未计入上面的配对测试。日常使用时首次提问可能明显慢于预热结果。

## 第一阶段的线程和权重重排测试

三轮测试的合并输出速度中位数从 **17.99** 提高到 **23.30 token/s**，提升约 30%。输入速度中位数提高约 114%。归纳题从提交到第一个 token 的时间中位数减少约 53%。仍未达到单会话连续输出 200 token/s。

| 第一阶段的设置 | 输入 token/s | 写作 token/s | 归纳 token/s | 合并输出 token/s | 归纳首 token | 三题总时长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU，4 线程 | 24.77 | 17.91 | 18.07 | 17.99 | 5.18 秒 | 15.57 秒 |
| CPU + 权重重排，8 线程 | 52.90 | 24.15 | 23.56 | 23.30 | 2.42 秒 | 10.16 秒 |

[模拟器默认设置](simulator-settings.png)对内置 Qwen4 启用 CPU 权重重排，线程数取系统可用逻辑 CPU 数与 8 的较小值。该选择让进程内存峰值从约 230 MiB 上升至约 1582 MiB，常驻集峰值从约 6.5 GiB 上升至约 7.8 GiB。权重重排在内存中完成，没有增加磁盘文件。若 Mac 的可用内存有限，请选普通 CPU。

### 第一阶段测量条件和原始记录

同一个构建、预热过的系统文件缓存、同一台主机，测试进程每轮重新启动。每轮内的三个问题使用独立上下文和相同的模型实例。温度 0、上下文 1024、每批最多 32 token、单次回复最多 64 token。算术回答应为 5，实际用了 1 个输出 token。写作和归纳各输出 64 个 token。按每轮的两段回答计算合并速度，分子为 126 个词元间隔，分母为两段解码秒数之和。上表各列分别取三轮中位数。

- 普通 CPU 的三轮记录为[第一轮](sim-final-cpu-4-1.json)、[第二轮](sim-final-cpu-4-2.json)、[第三轮](sim-final-cpu-4-3.json)。合并输出速度为 17.81、18.13、17.99 token/s。
- 权重重排的三轮记录为[第一轮](sim-final-repack-8-1.json)、[第二轮](sim-final-repack-8-2.json)、[第三轮](sim-final-repack-8-3.json)。合并输出速度为 23.30、25.84、23.25 token/s。
- 另做了[上限 256 的长回答](sim-final-repack-8-long.json)。写作自然结束于 158 token，连续输出 22.99 token/s。归纳到达 256 token 上限，连续输出 22.88 token/s。合并 412 个词元间隔，得到 **22.92 token/s**。[查看长回答截屏](simulator-long.png)

### 选择参数的依据

- [旧库初次启动](sim-dot-cpu-4.json)的首题延迟约 10.29 秒，[再启动](sim-dot-cpu-4-warm.json)约 1.84 秒。文件缓存影响明显，因此正式对照在相同的预热条件下做。
- 使用 FP16 和 I8MM 编译后，[普通 4 线程](sim-i8-cpu-4-warm.json)合并解码约 17.75 token/s，[普通 8 线程](sim-i8-cpu-8-warm.json)约 23.91 token/s。单换指令集没有明显收益。线程数是这组对比里的主要变量。
- 重排后的[4 线程](sim-i8-repack-4.json)、[6 线程](sim-i8-repack-6-warm.json)和[8 线程](sim-i8-repack-8-warm.json)单次分别测得 19.03、21.74 和 24.81 token/s。单次结果用于选择复测项目。
- 每批最多 256 token 的[第一轮](sim-repack8-b256-1.json)、[第二轮](sim-repack8-b256-2.json)、[第三轮](sim-repack8-b256-3.json)没有持续改善，最终保留 32。
- 模拟器报告 Apple2 GPU，缺少所需的 SIMD 分组能力。试验构建[首次加载着色器](sim-i8-cpu-4.json)时额外花费约 19.71 秒。[Metal 试验](sim-i8-metal-8.json)的算术题产生了重复感叹号。已将这次结果排除，并在模拟器构建中移除该后端。真机仍保留 Metal。

## 在工程目录复现

先启动一个 arm64 iOS 模拟器。首次运行用第一条命令安装 Debug 版并复制模型，后两条只运行测速。最后两条可以用已保存的测量记录重算表格。

```bash
Scripts/simulator.sh qwen4
Scripts/benchmark-simulator.sh qwen4 cpu 4 64
Scripts/benchmark-simulator.sh qwen4 repack 8 64
python3 Scripts/metrics.py Docs/Measurements/sim-final-cpu-4-[123].json
python3 Scripts/metrics.py Docs/Measurements/sim-final-repack-8-[123].json
```

第一轮点积和线程池优化的记录可直接复核。

```bash
d=Docs/Measurements
python3 Scripts/metrics.py "$d"/sim-native-new-[123].json
python3 Scripts/metrics.py "$d"/sim-native-long-new-[123].json
python3 Tests/CompareAnswers.py "$d"/sim-final-repack-8-1.json "$d"/sim-native-{old,new}-[123].json
python3 Tests/CompareAnswers.py "$d"/sim-final-repack-8-long.json "$d"/sim-native-long-{old,new}-[123].json
```

要重新构建对照组和优化组，先按上文安装模型，再运行下列命令。省略 `simulator.sh` 的模型参数可复用已安装的分片。若需保留每次结果，请在下一轮测速前另存 `.build/sim-qwen4-repack-8-max64.json`。将 64 改成 256 即可复测长回答。

```bash
QWEN_SIM_KERNELS=0 Scripts/build-llama.sh iphonesimulator
Scripts/simulator.sh
SIMCTL_CHILD_QWEN_NO_POOL=1 SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER=1 Scripts/benchmark-simulator.sh qwen4 repack 8 64
QWEN_SIM_DECODE=0 Scripts/build-llama.sh iphonesimulator
Scripts/simulator.sh
SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER=1 Scripts/benchmark-simulator.sh qwen4 repack 8 64
Scripts/build-llama.sh iphonesimulator
Scripts/simulator.sh
```
