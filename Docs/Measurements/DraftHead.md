# Qwen4 的动态草稿词表和双行验证

本页对照完整和动态草稿。后续的[主模型验证测试](Verification.md)保持两版都用动态草稿，单独比较主模型和线程同步的改动。

在 M2 Pro、32 GB 内存的 iOS 17.2 arm64 模拟器上测试。推理引擎为 llama.cpp b13721，使用 8 线程、CPU 权重重排、温度 0 和同一份 Qwen4-35B-A3B 混合量化 GGUF。未新增下载，未更新 iPhone 静态库或手机上的应用。

## 如何减少计算

主模型仍对 **248,320** 个词元打分，所有输出都经主模型确认。单步 MTP 开启时，每轮用内置 NextN 预测一个候选。只有候选与主模型贪心结果相等，第二行才可以用于继续生成。猜错时从主模型的第一行继续，撤销未通过验证的状态。

- [选择词表区间](../../Scripts/Native/Sampling.cpp)时，将前 245,760 个词元等分成 60 个区间，用主模型已经确认的每行分数更新一次排序。区间的当前排名由其中的最高分决定。重要度等于上次的 0.875 倍，加上当前名次的平方根倒数，名次从 1 开始。每次回复清空历史，按当前对话生成的内容重新排序。
- [草稿输出层](../../Scripts/Native/draft-head.patch)只计算排名前 24 个区间，并保留包含结束符的最后 2,560 个词元。合计计算 100,864 项，约为完整词表的 40.6%。其他位置写入负无穷，分数张量大小不变。这个比例只适用于草稿的最后一次矩阵向量乘，整张计算图仍有其余开销。
- [应用内调用](../../Backends/LlamaCpp/Apple/LlamaCppBackend.swift)只在草稿解码期间传入选择结果。目标图与草稿图共享权重，标记只放在草稿的输出操作上。原版采样、非 8 线程、不支持的投影格式以及分配空间不足都会保留完整草稿计算。调试记录中的 `testDraftBands` 按实际输出分数检查普通区间数，最后的特殊区间单独保留。
- [IQ1_S 和 IQ1_M 专家](../../Scripts/Native/IQ1Rows.h)对同一输入同时计算多个输出行。两行输入选中同一专家时共用一次解包。[循环层](../../Scripts/Native/DeltaState.h)连续处理同一状态行上的两次更新。需要回滚时保留原状态，临时结果另存。[卷积转置](../../Scripts/Native/SmallOps.h)按通道分工，并校验步幅和地址重叠。

## 同一个 App 的 MTP 对照

[测量脚本](../../Scripts/benchmark-draft-head.sh)对同一份模拟器 Debug App 只切换草稿的输出范围。先跑一次[普通聊天预热](draft-app/app-mtp-warm.json)。第一轮先编程、后写作，每组先完整、后动态。第二轮组间和组内都反过来。追加的第三轮、第四轮重复这个顺序。每次启动运行一道算术和两道长题。51 条 App 记录均核对题面、输入输出计数、回答与采样 ID，包含实际采样到的结束符。采样检查以[上一版的普通解码](Rows.md)为准。

合并输出速度为四轮长回答输出间隔的总数除以对应解码总秒数，首词之前和结束符不计入输出速度。每种模式编程合计 2,040 个间隔，写作归纳合计 1,648 个间隔。单轮中位数为四次单轮速度的中位数。输入速度包含模板。首词是长题平均等待，两题总秒是每轮两道长题总耗时的均值。峰值为四轮进程峰值均值，单位为 MiB，文件映射页还会占用额外常驻内存。

| 任务 | MTP 草稿 | 第一轮 | 第二轮 | 第三轮 | 第四轮 | 合并输出 token/s | 单轮中位数 | 输入 token/s | 命中 | 首词秒 | 两题总秒 | 峰值 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 完整 | [33.02](draft-app/code-full-1.json) | [44.40](draft-app/code-full-2.json) | [38.12](draft-app/code-full-3.json) | [45.08](draft-app/code-full-4.json) | 39.52 | 41.26 | 46.34 | 988/1044 | 1.361 | 15.63 | 1659.4 |
| 编程 | 动态 | [46.07](draft-app/code-bands-1.json) | [44.03](draft-app/code-bands-2.json) | [46.17](draft-app/code-bands-3.json) | [46.91](draft-app/code-bands-4.json) | 45.77 | 46.12 | 69.39 | 980/1052 | 0.921 | 12.98 | 1659.0 |
| 写作归纳 | 完整 | [35.26](draft-app/writing-full-1.json) | [39.03](draft-app/writing-full-2.json) | [35.99](draft-app/writing-full-3.json) | [37.16](draft-app/writing-full-4.json) | 36.81 | 36.58 | 66.60 | 624/1028 | 1.287 | 13.81 | 1648.0 |
| 写作归纳 | 动态 | [39.69](draft-app/writing-bands-1.json) | [39.11](draft-app/writing-bands-2.json) | [38.38](draft-app/writing-bands-3.json) | [36.42](draft-app/writing-bands-4.json) | 38.36 | 38.75 | 69.10 | 624/1028 | 1.242 | 13.26 | 1645.9 |

编程的四轮合并速度从 39.52 到 45.77 token/s，写作归纳从 36.81 到 38.36 token/s，分别高出 15.8% 和 4.2%。两组都是四轮中有三轮更快。编程的完整模式在第一轮和第三轮较慢，连输入速度也明显波动。动态词表只影响生成期，输入速度和首词等待的差异不能归功于草稿优化。四轮中位数的差距分别为 4.86 和 2.17 token/s，样本不足以保证固定百分比的加速。

每轮两道编程题输入为 61 和 62 个 token，输出各 256 个。写作与归纳输入为 37 和 130 个，输出为 158 和 256 个。相关数据包含 16 次正式启动、一次预热，共核验 7,578 个采样 ID。每次正式启动另有输入 38 个 token 的算术题，答案为 5。各任务的详细记录可点击表中的单轮速度查看。

## 额外语言测试

| 多语言测试 | 第一轮 | 第二轮 | 第三轮 | 第四轮 | 合并输出 token/s | 单轮中位数 | 提案命中 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 普通 | [39.40](draft-app/lang-base.json) | — | — | — | 39.40 | — | — |
| 完整草稿 | [40.21](draft-app/lang-full.json) | [40.26](draft-app/lang-full-2.json) | [40.04](draft-app/lang-full-3.json) | [38.99](draft-app/lang-full-4.json) | 39.87 | 40.12 | 348/668 |
| 动态草稿 | [38.82](draft-app/lang-bands.json) | [19.56](draft-app/lang-bands-2.json) | [39.89](draft-app/lang-bands-3.json) | [38.03](draft-app/lang-bands-4.json) | 31.19 | 38.42 | 328/688 |

这组题在选定 24 个区间之后加入。使用模拟器独立进程，普通解码只运行一次作为词元对照，完整和动态草稿按正反顺序各做两组。题目要求用日语写图书馆里的猫、用阿拉伯语写火车故事再译成西班牙语。两道长题都达到 128 token 上限。核验的是可见输出 ID 和输入计数，未评价翻译完成度和语言质量。独立进程不记录结束符。

动态草稿四轮命中率均从 52.1% 降至 47.7%，提案平均耗时的中位数从 3.51 毫秒降至 2.33 毫秒。每轮多做五次主模型调用，抵消了部分收益。动态模式第二轮只有 19.56 token/s，该轮每次主模型验证平均耗时 70.54 毫秒，其他三轮为 34.76 至 36.44 毫秒，原因未确定。保留全部数据，四轮合并为 31.19 token/s，单轮中位数 38.42 也低于完整模式的 40.12。这两道题都未参与挑选区间数量，结果提示其他语言和题型也可能出现退化。

## 独立进程对照

这组数据来自接入前的[独立程序](../../Tests/SimulatorMTP.swift)，不包含界面渲染和聊天记录。先按上一版、只改内核、只改内核、上一版测写作归纳，使用完整词表。再把新内核和草稿选择一起链接，先测 16、24、完整，第二轮反序。两个完整词表对照分属不同批次，不能把批次间波动算成代码收益。每轮每种模式的可见输出 ID 与同题的普通解码一致。预测耗时是每次提案平均耗时，验证耗时是每次主模型调用平均耗时，含不带候选的调用。

| 任务 | 普通区间数 | 第一轮 | 第二轮 | 输出 token/s | 预测毫秒 | 验证毫秒 | 命中数 / 提案数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 写作归纳 | 上版 60 | [35.74](draft-sweep/baseline-1.json) | [39.85](draft-sweep/baseline-2.json) | 37.68 | 3.74 | 38.81 | 312/514 |
| 写作归纳 | 只改内核 60 | [36.08](draft-sweep/fastbin-1.json) | [41.81](draft-sweep/fastbin-2.json) | 38.73 | 3.84 | 37.56 | 312/514 |
| 写作归纳 | 60 | [40.74](draft-sweep/head-0-chat.json) | [37.89](draft-sweep/rev-0-chat.json) | 39.26 | 3.75 | 37.10 | 312/514 |
| 写作归纳 | 16 | [40.88](draft-sweep/head-16-chat.json) | [43.39](draft-sweep/rev-16-chat.json) | 42.10 | 2.21 | 35.89 | 312/514 |
| 写作归纳 | 24 | [43.03](draft-sweep/head-24-chat.json) | [41.85](draft-sweep/rev-24-chat.json) | 42.44 | 2.50 | 35.31 | 312/514 |
| 编程 | 60 | [49.79](draft-sweep/head-0-code.json) | [45.67](draft-sweep/rev-0-code.json) | 47.64 | 3.98 | 36.76 | 494/522 |
| 编程 | 16 | [49.41](draft-sweep/head-16-code.json) | [49.57](draft-sweep/rev-16-code.json) | 49.49 | 2.40 | 36.21 | 486/530 |
| 编程 | 24 | [52.37](draft-sweep/head-24-code.json) | [48.87](draft-sweep/rev-24-code.json) | 50.56 | 2.61 | 35.47 | 490/526 |

24 个区间在这两组题上的合并速度最快，编程题比 16 个区间多命中 4 次。样本量很小，选择结果只能作为试验配置。App 默认关闭 MTP，用户开启时才会用到这条路径。未给日常非零温度聊天套用投机采样。

### 距离 200 token/s 还有多远

独立进程的 24 区间编程组，1,020 个解码间隔耗时 20.17 秒，其中主模型 530 次调用合计 18.80 秒，约占 93.2%。保持命中率和主模型耗时不变，即使把草稿开销降到零，这一组也只有约 54.3 token/s。若要到 200 token/s，同样的 1,020 个间隔只有 5.10 秒，每次主模型调用最多约 9.62 毫秒，还没有给草稿留出时间。这个估算仅适用于本轮命中率和验证批次。下一步更值得测的是如何缩短主模型的矩阵乘与同步等待，以及如何让一次验证通过更多有效词元。

### 数值测试和复现

[数值测试摘要](draft-tests.txt)包含 IQ1_S、IQ1_M 各 9,792 个逐位一致的结果，以及循环层、专家批次、卷积、双行投影和回退路径的验证。[草稿投影专项测试](../../Tests/DraftProjection.cpp)用同一份 CPU 重排实现和合成输入，逐项检查 6,309,888 个完整或保留分数与原结果逐位一致，另有 2,629,632 个被跳过的分数为负无穷。覆盖四线程回退、掩码为空和主模型忽略草稿选择。[引擎回归](draft-regression.txt)覆盖连续对话、取消、长度限制、关闭预测、改变温度和内存降档。

在工程根目录核对记录，无需模型或模拟器。

```bash
python3 -B Tests/VerifyDraftHead.py Docs/Measurements/draft-app
python3 -B Tests/VerifyDraftHead.py --sweep Docs/Measurements/draft-sweep
python3 -B Tests/TestVerifyDraftHead.py
```

实际复测需要支持 I8MM 的 Mac、一台已启动的 arm64 iOS 模拟器以及现有的 Qwen4 分片。下方仅构建模拟器。若模拟器已导入权重，省略 `Scripts/simulator.sh` 的 `qwen4` 参数即可。测试完成时会重新启动正常的 App。测速脚本首行会打印本次记录目录。

```bash
Scripts/build-llama.sh iphonesimulator
Scripts/check-simulator.sh
Scripts/check-draft-head.sh
Scripts/simulator.sh qwen4
Scripts/check-app-mtp.sh
Scripts/benchmark-draft-head.sh
```

单次对照可用 `SIMCTL_CHILD_QWEN_MTP_FULL_VOCAB=1 SIMCTL_CHILD_QWEN_BENCH_MTP=1 Scripts/benchmark-simulator.sh qwen4 repack 8 256`。构建时使用 `QWEN_SIM_DRAFT_HEAD=0` 可去掉动态投影补丁，使用 `QWEN_SIM_IQ1_ROWS=0` 可关闭 IQ1 多行计算。动态投影专项测试要求保留补丁。独立进程默认计算完整草稿词表。
