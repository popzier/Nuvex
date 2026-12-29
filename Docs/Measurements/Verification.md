# Qwen4 主模型双行验证提速

在 32 GB M2 Pro 的 iOS 17.2 arm64 模拟器上用 llama.cpp b13721 实测。新旧两版都用相同的 Qwen4-35B-A3B 混合量化权重、CPU 权重重排、8 线程、温度 0、单步 MTP 和[动态草稿词表](DraftHead.md)。普通区间数为 24，主模型仍计算 248,320 个词元的分数。只有主模型确认的词元才进入回复。本轮没有修改手机上的应用、真机静态库、量化精度或模型文件。

## 已安装 App 的结果

[脚本](../../Scripts/benchmark-app-rows.sh)在同一模拟器交替安装两个 Debug 构建。每次安装后逐字节核对执行文件，保留了[安装次序和校验值](verify-app/versions.txt)。前半先旧版后新版，各先编程后写作。后半先新版后旧版，各先写作后编程。完成后重新安装新版，恢复正常启动。系统文件缓存未清空。

每次冷启动运行一道算术题和两道长题。算术题输入 38 个 token，回答 5，用于检查模型行为。编程两题输入分别为 61 和 62，输出各 256。写作归纳输入 37 和 130，输出 158 和 256。核对题面、回答、输入输出计数、实际采样 ID、草稿区间数和提案命中数。24 条记录共 3,724 个采样 ID，包含采样到的结束符。同一个问题的采样 ID 与普通解码基准一致。

表中各轮单位为 token/s，合并速度为长题可见输出间隔总数除以对应连续解码总秒数，不计每题首词等待和结束符。每版编程共 1,020 个间隔，写作归纳共 824 个。首词秒为四次长答平均值，两题总秒为每轮两次长答总耗时的平均值。可点击单轮速度查看原始记录。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [25.00](verify-app/prior-code-1.json) | [45.75](verify-app/prior-code-2.json) | 32.33 | 2.094 | 19.96 | 29.89 | 490/526 |
| 编程 | 新版 | [47.44](verify-app/rows-code-1.json) | [35.06](verify-app/rows-code-2.json) | 40.32 | 1.601 | 15.85 | 39.27 | 490/526 |
| 写作归纳 | 上一版 | [29.33](verify-app/prior-writing-1.json) | [39.13](verify-app/prior-writing-2.json) | 33.52 | 1.598 | 15.53 | 53.37 | 312/514 |
| 写作归纳 | 新版 | [39.38](verify-app/rows-writing-1.json) | [35.29](verify-app/rows-writing-2.json) | 37.22 | 1.390 | 13.90 | 61.62 | 312/514 |

此次两轮合并，编程从 32.33 到 40.32 token/s，写作归纳从 33.52 到 37.22 token/s。**第一轮两组均较快，第二轮两组均较慢。** 这批记录不足以说明 App 可以稳定提速。编程第一轮的旧版平均首词等待 3.272 秒，第二轮降至 0.916 秒。新版分别为 0.911 和 2.290 秒。连提示处理速度也有较大波动。两次启动之间的系统负载和文件缓存情况无法完全控制。上一批[同机的动态草稿实验](DraftHead.md)里，旧版四轮曾测得 45.77 和 39.40 token/s，均高于此次新版的两轮合并速度。

## 具体改动

- [共享专家权重](../../Scripts/Native/BatchExperts.h)。先按实际专家编号给槽位分组。同组两个输入使用同一块 [IQ2_XXS 或 IQ2_XS 权重](../../Scripts/Native/IQ2Shared.h)，分别计算两次点积。门控和上投影使用各自 token 的激活，下投影按完整槽号取值。孤立槽、奇数尾行和不支持的宽度保留独立计算。
- [双行 Q4_K](../../Scripts/Native/PairQ4.h)。把每 32 个 Q8 激活的和拆成两个有符号字节。低位在 −128 到 127 之间，原和等于低位加高位乘 256。用 I8MM 计算偏置，最后写回时再调整通道顺序。权重没有重新量化。
- [路由和 BF16 投影](../../Scripts/Native/FloatPair.h)。在同一次权重读取中计算相邻两行和两个输入位置。路由保持四个 FP32 累加器的归并次序，BF16 仍以 FP32 相乘、FP64 累加。检查连续布局、宽度、精度、地址范围和线程数，其他形状走原路径。
- [归一化](../../Scripts/Native/rms.patch)。将两个位置各四行的任务分配给八个线程。每个线程处理一整行，保持原来的求和次序。广播权重、输入输出重叠、非连续布局均按实际形状检查。
- [同步](../../Scripts/Native/verify.patch)。八线程计算图使用一个无符号原子计数器。每八次到达翻转第 3 位，前三位保存当前轮已经到达的线程数。读改写使用 acquire-release，其余线程用 acquire 等待进位。等待者尚未离开时，下一轮无法凑齐同一组八个线程。其他线程数保持原屏障。没有取消节点间依赖或停止检查。

## 两组独立进程测试

两组测试都先对每个版本用上限 64 预热，再以 256 为上限先测编程、再测写作。每个题组内按旧、新、新、旧的顺序独立启动。每轮都与普通解码核对所有可见 token ID，另核对输入计数、实际投影范围、提案数、接受数、验证行数和主模型调用数。独立程序不记录结束符 ID。时间包含采样和必要的回滚，验证毫秒是每次主模型调用的平均耗时，含没有候选的调用。独立程序不包含 SwiftUI 和聊天记录开销。

### 接入前的内核对照

使用上一版静态库，替换其中涉及的计算对象。早期探索中一次压力测试与一次写作试跑重叠，两者随后分开重跑。下表为单独执行的完整对照，全部轮次保留。

| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [50.15](verify-engine/base-code-1.json) | [51.76](verify-engine/base-code-2.json) | 50.95 | 2.49 | 35.30 | 490/526 |
| 编程 | 新版 | [53.69](verify-engine/all-code-1.json) | [54.20](verify-engine/all-code-2.json) | 53.94 | 2.35 | 33.35 | 490/526 |
| 写作归纳 | 上一版 | [43.41](verify-engine/base-chat-1.json) | [43.17](verify-engine/base-chat-2.json) | 43.29 | 2.27 | 34.76 | 312/514 |
| 写作归纳 | 新版 | [45.50](verify-engine/all-chat-1.json) | [45.44](verify-engine/all-chat-2.json) | 45.47 | 2.23 | 33.03 | 312/514 |

### 正式静态库对照

[复测脚本](../../Scripts/benchmark-verification.sh)用相同的 Swift 代码，分别链接改动前和正式重建的模拟器静态库。四个计时组合与接入前的测试各自汇总，未把两个批次的结果混算。

| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [48.70](verify-release/base-code-1.json) | [50.84](verify-release/base-code-2.json) | 49.75 | 2.50 | 36.20 | 490/526 |
| 编程 | 新版 | [53.43](verify-release/all-code-1.json) | [52.82](verify-release/all-code-2.json) | 53.12 | 2.34 | 33.91 | 490/526 |
| 写作归纳 | 上一版 | [41.91](verify-release/base-chat-1.json) | [43.53](verify-release/base-chat-2.json) | 42.71 | 2.25 | 35.34 | 312/514 |
| 写作归纳 | 新版 | [44.44](verify-release/all-chat-1.json) | [43.77](verify-release/all-chat-2.json) | 44.11 | 2.44 | 33.91 | 312/514 |

正式库的两轮合并输出，编程提高约 6.8%，写作归纳提高约 3.3%。编程主模型单次调用从 36.20 降至 33.91 毫秒，写作归纳从 35.34 降至 33.91 毫秒。两组独立对照的方向一致。两轮实际 App 的波动更大，不能用这组数字代替用户在 App 中得到的速度。

按新版正式库的编程组估算，1,020 个输出间隔耗时 19.20 秒，其中 530 次主模型验证耗时 17.97 秒，占约 93.6%。如果保持调用次数不变，即使不花时间生成草稿，速度也只在 56.8 token/s 左右。目标 200 token/s 要求同一批间隔总共不超过 5.10 秒。保持现在的命中数，每次主模型调用的时间需要低于 9.62 毫秒，还要给草稿留出预算。这个估算仅适用于当前单步策略和题组。

## 主模型时间花在哪里

[计时脚本](../../Scripts/profile-verification.sh)只在独立程序中替换一份带计时的 CPU 对象。模拟器应用不包含这些计时器。仅选取主模型的双行验证图，跳过前 6 张，再连续测 32 张。每张图按工作线程 0 看到的墙钟时间统计，融合算子计在第一个节点上。节点末尾等待包含在各项内，含其他线程尚未完成工作的时间，未单独计入算子内部屏障。等待不能与各项时间再次相加。不同时间段的系统负载、缓存情况和计时开销都会影响结果，这组数据仅用于定位耗时。各次输出与上限 64 的普通解码逐个可见 ID 一致。

| 测试与逐节点记录 | 输出 ID | 稠密矩阵乘 | 专家 | 循环层 | 其他 | 总计毫秒 | 其中末尾等待 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [上一版](verify-trace/prior.txt) | [记录](verify-trace/prior.json) | 18.233 | 10.658 | 1.855 | 7.022 | 37.767 | 6.997 |
| [新版初测](verify-trace/current.txt) | [记录](verify-trace/current.json) | 18.851 | 37.804 | 2.048 | 6.242 | 64.944 | 12.039 |
| [新版复测](verify-trace/events.txt) | [记录](verify-trace/events.json) | 16.749 | 8.866 | 1.757 | 5.917 | 33.288 | 4.431 |
| [同一程序再次启动](verify-trace/repeat.txt) | [记录](verify-trace/repeat.json) | 15.510 | 8.677 | 1.701 | 5.296 | 31.183 | 3.178 |

新版初测的 80 个专家节点合计异常偏高。最慢的是第 10、6、5 层的 IQ1_S 门控与上投影融合节点，平均分别为 1.657、1.650 和 1.527 毫秒。IQ1_S 专家节点合计 20.16 毫秒，而上一版初测是 3.09 毫秒。IQ1_S 的解包代码在本次实验中未改动。此轮没有收集进程缺页事件，无法确认异常来自调页、调度或其他原因。

为此在[独立程序计时器](../../Tests/TraceVerification.py)中加入进程级 TASK_EVENTS_INFO 采样。新版两次复测均每次收集 32 张图，每次共实际调度 1,280 个 FP32 和 704 个 BF16 双行节点。分别观察到 21,636 和 21,584 次缺页，系统报告的 pageins 均为 0。缺页次数不能直接解读为从存储读取的次数。两次复测都没有重现此前专家部分的大幅变慢。复测中稠密矩阵乘约占整图的一半，仍是最大的计算项。

## 如何复测

核验保存的原始记录不需要模型或模拟器。

```bash
python3 -B Tests/VerifyRowKernels.py --app-dynamic Docs/Measurements/verify-app
python3 -B Tests/VerifyRowKernels.py --target Docs/Measurements/verify-engine
python3 -B Tests/VerifyRowKernels.py --target Docs/Measurements/verify-release
python3 -B Tests/TraceVerification.py Docs/Measurements/verify-trace/repeat.txt
```

重新测量需要支持 I8MM 的 Apple Silicon Mac、已启动的 arm64 模拟器、Mac 本地的两片模型和已导入同一份分片的模拟器 App。在工程目录执行。下面把新旧版本分别保留在临时目录中。关闭 `QWEN_SIM_VERIFY` 时，八线程屏障、浮点双行、归一化调度、Q4_K 修正和新增的 IQ2 共享路径都切回上版。可单独设置 `QWEN_SIM_IQ2_SHARED=0` 隔离 IQ2 改动。旧版与新版都保留动态草稿词表。

```bash
mkdir -p .build
trial=$(mktemp -d .build/recheck.XXXXXXXX)
app=.build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app
QWEN_SIM_VERIFY=0 Scripts/build-llama.sh iphonesimulator
Scripts/simulator.sh
cp -R "$app" "$trial/prior.app"
cp Vendor/iphonesimulator/libllama.a "$trial/prior.a"
Scripts/build-llama.sh iphonesimulator
Scripts/check-simulator.sh
Scripts/check-draft-head.sh
QWEN_CHECK_LANE=1 QWEN_MTP_PARALLEL=1 Scripts/check-pair.sh
Scripts/simulator.sh
Scripts/check-app-mtp.sh
QWEN_ROW_DRAFT=24 Scripts/benchmark-app-rows.sh "$trial/prior.app" "$app"
Scripts/benchmark-verification.sh "$trial/prior.a" Vendor/iphonesimulator/libllama.a
Scripts/profile-verification.sh
```

[数值测试记录](verify-tests.txt)包括 IQ2 共享和退回路径的 29,600 个输出、Q4_K 的 401,408 个双行结果、RMS 的 1,019,904 个浮点结果，以及混合线程池的 352 次图执行。其中 71 次取消，95 次连续使用八线程，包含 20 次取消后立即复用八线程。[引擎回归](verify-regression.txt)还覆盖连续对话、取消后重建、非零温度回退和内存降档。
