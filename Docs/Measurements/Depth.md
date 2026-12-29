# Qwen4 按命中率调整预测长度

后续[计算与专家缓存对照](Compute.md)保持这里的动态候选规则不变，更新了模拟器 CPU 内核，单独比较 Metal 输出投影并回放专家访问。

[延长预测窗口的对照](ExpertTiles.md#测试更长的预测窗口)记录了最多三个、五个和七个候选时的实测速度、命中和验证次数。

2026-12-27，M2 Pro，32 GB 内存，iOS 17.2 arm64 模拟器。使用原来的 12.63 GB GGUF、llama.cpp b13721、CPU 权重重排、8 线程、上下文 1024、温度 0，每题最多生成 256 个 token。没有安装额外草稿模型，也没有改动 iPhone。这些记录不用于估计手机速度。

## 从 MobiInfer 借鉴了什么

[MobiInfer 官方实测表](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/5b8b26ae3b62c9efbb2f4defe4a1382a17a2d1c1/README.md#性能数据)中，骁龙 8 Elite Gen 5 的 Hexagon NPU、Q2_K、Fast-LES-Q4_0 与 DFlash2 Q4_0 组合在交互投机解码时达到 76.7 token/s，中文代码为 58.3。4 GB 预算和分屏游戏是另外两次测试。此前在模拟器上试过[跨层预取和 DFlash2](Lookahead.md)，这次采用同样的批量验证思路，沿用 GGUF 自带的 NextN 预测层。当前没有移植 Hexagon NPU、DMA 或其专家内存池。

## 模拟器 App 实测

同一个 Debug App 先运行旧版，再连续两轮新版，最后恢复旧版复测。每轮两组问题，第二轮倒序。用[安装记录](depth-app/versions.txt)核验构建身份，对照普通解码逐个核验输入、完整回答、每个词元 ID 和结束符。单步和动态版都用 24 个动态区间。首词取两道长题的平均值，包含请求准备。输入按未缓存提示词元总数除以提示处理时间计算，排除模型加载。两题总时间为各轮两道长答端到端时间的平均值。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 单步 | [26.35](depth-app/prior-code-1.json) | [42.76](depth-app/prior-code-2.json) | 32.61 | 2.117 | 19.87 | 29.59 | 490/526 |
| 编程 | 动态 | [46.96](depth-app/rows-code-1.json) | [36.57](depth-app/rows-code-2.json) | 41.12 | 1.207 | 14.82 | 52.47 | 672/746 |
| 写作归纳 | 单步 | [30.58](depth-app/prior-writing-1.json) | [41.37](depth-app/prior-writing-2.json) | 35.17 | 1.652 | 15.07 | 51.60 | 312/514 |
| 写作归纳 | 动态 | [39.02](depth-app/rows-writing-1.json) | [37.23](depth-app/rows-writing-2.json) | 38.11 | 1.381 | 13.61 | 62.00 | 320/522 |

每版两轮共核对 1,862 个采样 ID。单步版和动态版的进程占用峰值分别为 1,660.7 和 1,677.9 MiB。这里使用系统的 phys_footprint，包含映射页的常驻内存峰值另记在原始 JSON 中。

两轮合并，动态版编程输出 41.12 token/s，写作归纳 38.11 token/s。**第二轮两组都低于单步版**。第一轮单步版的算术题首词等了 10.68 秒，第二轮状态已不同。即使排除算术题，提示处理速度也相差明显。仅凭这两轮不能把全部差异归因于预测策略，普通构建继续使用单步验证。实验版保留在模拟器，需手动打开 MTP。

## 模拟器独立进程

每题组有一道算术题和两道长答。算术题只检查输出。编程长答输入分别为 61 和 62 个 token，均输出 256 个。写作归纳长答输入 37 和 130 个，输出 158 和 256 个。首词之后的可见输出间隔数除以对应时间，得到连续解码速度，不计结束符和预热。首词等待包括上下文创建和提示处理，模型已加载。每个题组先测普通解码，分别用 64 上限预热，再按单步、动态、动态、单步顺序独立启动。最后单独测一轮固定三步。

| 任务 | 策略 | 首轮 token/s | 次轮 token/s | 合并 token/s | 平均首词秒 | 每轮主模型调用 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 编程 | 普通 | [39.12](depth-engine/code-baseline.json) | — | 39.12 | 0.844 | 510 |
| 编程 | 单步 | [52.68](depth-engine/code-mtp-1.json) | [51.98](depth-engine/code-mtp-2.json) | 52.33 | 0.929 | 265 |
| 编程 | 动态 | [54.70](depth-engine/code-dynamic-1.json) | [58.18](depth-engine/code-dynamic-2.json) | 56.39 | 0.924 | 174 |
| 编程 | 固定三步 | [62.19](depth-engine/code-mtp3.json) | — | 62.19 | 0.868 | 149 |
| 写作归纳 | 普通 | [40.31](depth-engine/chat-baseline.json) | — | 40.31 | 1.077 | 413 |
| 写作归纳 | 单步 | [45.10](depth-engine/chat-mtp-1.json) | [43.37](depth-engine/chat-mtp-2.json) | 44.22 | 1.204 | 258 |
| 写作归纳 | 动态 | [44.24](depth-engine/chat-dynamic-1.json) | [45.94](depth-engine/chat-dynamic-2.json) | 45.08 | 1.209 | 254 |
| 写作归纳 | 固定三步 | [37.23](depth-engine/chat-mtp3.json) | — | 37.23 | 1.224 | 197 |

相较单步，动态预测的编程组提高 7.76%，写作归纳组提高 1.94%。写作组两次对照一慢一快，尚不足以证明有稳定收益。固定三步在写作组的第三个候选只命中 41/194。多算的候选让平均验证耗时从 33.98 ms 增至 49.70 ms，抵消了少调用主模型的好处。只跑一轮的固定策略用作诊断。上述小题组也用于挑选阈值，无法代表其他任务。

独立进程用[逐题检查脚本](../../Tests/CompareDepth.py)核对题目、输入长度、全部可见 token ID、预测范围、回滚与验证次数。两轮的提案、命中和回滚直方图完全一致。在此次测量后，把独立程序的进程级开关改为线程池级开关，并将判断逻辑与 App 共用。下方 App 测量采用改动后的代码。

## 距离 200 token/s 还有多远

模拟器 App 的动态版平均输出间隔约为编程 24.3 ms、写作归纳 26.2 ms。200 token/s 要求 5 ms。独立进程编程组的 1,020 个间隔用了 18.09 秒，其中生成草稿用时 2.07 秒，348 次主模型验证用时 16.02 秒。若命中率与草稿耗时不变，总预算 5.10 秒只剩约 3.03 秒给主模型和其他开销，即单次验证要从 46.04 ms 降到 8.72 ms 以下。这只是当前工作负载下的预算估算。

另启进程测量[四行验证图](depth-engine/trace4.txt)，固定三个候选并核对[完整输出](depth-engine/trace4.json)。跳过前 6 张图后采样 32 张。单图中位数 48.88 ms。按节点时间求平均，稠密矩阵乘 21.11 ms，专家运算 17.83 ms，循环层 2.43 ms，其他 10.87 ms，共 52.23 ms。稠密矩阵乘和专家运算合占约 74.5%。这些时间已包括线程同步。采样窗口记录了 51,599 次缺页，实际从存储调入为零。这里的瓶颈主要是内存中的计算和权重访问，无法用这段时间估算真机冷启动的闪存预取收益。

## 实现与验证边界

- [Swift 推理流程](../../Backends/LlamaCpp/Apple/LlamaCppBackend.swift)每次回复重新统计。最近 16 次首候选至少命中 13 次后才允许继续预测，每次继续前要求当前草稿的最高分比第二名至少高 3。最多预测三个候选。第一步从不因分差小而丢弃已经算出的候选。接近输出上限时留一个位置给主模型。
- 预测层使用 24 个动态词表区间和末尾特殊词元。主模型对全部 248,320 个候选打分。每轮只处理主模型确认的前缀，拒绝时一次撤回所有未确认行。草稿层用过的临时隐藏状态也会撤回，下一轮用主模型对应行重放。匹配的结束符计入命中数，排除在可见文字和对话缓存之外。
- [多行 CPU 实现](../../Scripts/Native/Depth)按权重块组合三行或四行输入。Q4_K、Q5_K、Q8_0 使用现有权重布局，四行 FP32 路由按原有向量归约顺序计算，循环层在同一组状态行中依次重放已接受前缀并验证新输入。每次调用按线程池开关控制，提示阶段保留原有矩阵乘路径。三四行优化不写入默认静态库。
- 单独对比了 Q4_K、Q5_K、Q8_0 的 400,624、964,544 和 290,304 个输出，另用 648 次计算图执行核对分配与调度。循环状态测试覆盖 263 次图执行，路由和 BF16 投影按单词元结果逐位核对 77,952 个输出。App 引擎回归涵盖输出长度 1 至 3、结束符、多轮缓存、部分拒绝、主动停止、内存降档与非零温度回退。

[真实权重回归](depth-engine/regression.txt)中，128 个编程词元覆盖 17 次三候选验证和一次双词元回滚，追问复用了 188 个词元。在第 34 个输出词元确认第一项、另两项还未确认时取消，再以同一前缀追问，缓存复用为 0，结果与对照一致。

## 复测

需先启动一台 arm64 iOS 模拟器，Mac 支持 I8MM，本地备有项目使用的两份 Qwen4 权重。可先设置 `SIMULATOR_ID`。默认模拟器库已经构建且配套的 b13721 源码还在时，可略去第一条命令。

```bash
Scripts/build-llama.sh iphonesimulator
build=$(Scripts/check-depth.sh | tee /dev/stderr | tail -1 | awk '{print $NF}')
Scripts/check-depth-engine.sh "$build"
Scripts/benchmark-depth.sh "$build"
Scripts/profile-verification.sh --depth "$build"
Scripts/build-depth-app.sh "$build"
```

`Scripts/build-depth-app.sh` 只构建。首次使用可先运行 `Scripts/simulator.sh qwen4` 将两份本地模型放入模拟器并生成标准版。下列测试交替安装两版 App，最后保留实验版。模拟器设置中选择内置 Qwen4、CPU + 权重重排、8 线程、温度 0 并打开「多词元预测」。运行 `Scripts/simulator.sh` 可切回标准版，模型文件保留。

```bash
app=DD/Build/Products/Debug-iphonesimulator/Nuvex.app
QWEN_ROW_DRAFT=24 QWEN_ROW_DEPTH=1 Scripts/benchmark-app-rows.sh ".build/$app" "$build/$app"
python3 -B Tests/CompareDepth.py Docs/Measurements/depth-engine
python3 -B Tests/TraceVerification.py --four Docs/Measurements/depth-engine/trace4.txt
python3 -B Tests/VerifyRowKernels.py --app-depth Docs/Measurements/depth-app
```
