# Qwen4 模拟器的专家计算与路由优化

这里记录使用完整草稿词表的版本。后续的[动态草稿词表和双行验证](DraftHead.md)另有四轮对照。跨版本复测本页实验时，`Scripts/benchmark-app-rows.sh` 会要求两版 App 都使用完整草稿词表。

测试使用 M2 Pro、32 GB 内存和 iOS 17.2 arm64 模拟器。在 llama.cpp b13721 上用 CPU 权重重排和 8 线程运行 Qwen4-35B-A3B。两片 GGUF 仍合计约 12.63 GB。没有新增草稿模型，没有修改量化精度或手机上的应用。这些速度反映的是 Mac 宿主环境。

模拟器 App 中开启 MTP 后，编程连续输出从 33.82 提高到 37.75 token/s，写作归纳从 35.06 提高到 35.68 token/s。首词分别多等约 204 毫秒和 65 毫秒。编程开启 MTP 后平均每个输出间隔约 26.5 毫秒，距 200 token/s 的 5 毫秒仍有明显差距。这里比较的是同一版本的两个模式。

## 改了哪些计算

- [IQ2_XXS 专家](../../Scripts/Native/IQ2Rows.h)一次算同一专家的四个输出行，复用同一份 Q8_K 输入。512 维的 down 投影和 2048 维的 gate、up 投影分别走专门的循环。尾行使用原有点积。
- [路由和层间计算](../../Scripts/Native/SmallOps.h)在 256 个专家中保留前九个分数。第九个用于检查第八名是否并列。只有下游仅使用前八个索引、分数有限且入选顺序唯一时才省略全排序。并列时调用原版排序，沿用它的选择顺序。四路残差和逐行缩放按列分给各线程。若写入会改变广播因子，则回退到原版。
- [专家求和](../../Scripts/Native/MoeSum.h)让 2 到 8 个 token 的小批次也能在一个节点内完成八个专家的加权结果相加。每个位置仍按原顺序做七次 FP32 加法。[Q8_0 单行投影](../../Scripts/Native/SingleQ8.h)对较短的输入同时处理两组输出。没有取消或延后主模型的验证。
- [Q4_K 四字节交错](../../Scripts/Native/lane.patch)保留为可选实验。它只改变加载时的内存排布。单行和双行可直接读取，四行及以上的提示处理需临时恢复原排布。两轮完整模型对照中，切换排布并未进一步改善平均输出速度，因此默认关闭。在 CPU_REPACK 的实际加载测试中，两种内存排布确实不同。使用 1、2、3、4、5、8 和 32 行输入时，两边各执行 126 次计算图，7,223,040 个 FP32 输出逐位一致。

## 独立引擎对照

使用 [SimulatorMTP.swift](../../Tests/SimulatorMTP.swift) 测试写作和归纳，温度 0，上限 256。上一版使用[直接映射的 MTP 权重](MappedMTP.md)。每种组合独立启动两次，各运行一次算术、写作、归纳。先测 MTP 再测普通模式，每种模式按表格中的版本顺序逐个执行。第二轮各版本顺序反转。全部 36 条回答的题目、输入数和每个输出 ID 与[同一份基准](sim-dflash-256-baseline.json)一致。同模式下的验证批次与命中数不变。

正序与逆序列按单轮的 412 个连续输出间隔计算。合并速度取两轮的 824 个连续输出间隔除以对应解码总秒数。首词是四次长回答的平均等待，两题总秒是每轮写作和归纳从提交到完成的耗时之和再取平均。首道算术用于检查输出，不计时。未主动清理系统缓存。

| 版本 | 解码 | 正序 | 逆序 | 合并输出 token/s | 首词秒 | 两题总秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 上一版 | 普通 | [35.72](rows-engine/run-base-baseline.json) | [34.53](rows-engine/rev-base-baseline.json) | 35.11 | 1.111 | 13.99 |
| 新版 | 普通 | [38.41](rows-engine/run-fast-baseline.json) | [39.10](rows-engine/rev-fast-baseline.json) | 38.75 | 1.093 | 12.84 |
| 新版 + Q4_K 新排布 | 普通 | [38.14](rows-engine/run-duo-baseline.json) | [38.15](rows-engine/rev-duo-baseline.json) | 38.14 | 1.092 | 13.01 |
| 上一版 | MTP | [36.44](rows-engine/run-base-mtp.json) | [37.85](rows-engine/rev-base-mtp.json) | 37.13 | 1.162 | 13.47 |
| 新版 | MTP | [39.68](rows-engine/run-fast-mtp.json) | [39.11](rows-engine/rev-fast-mtp.json) | 39.39 | 1.185 | 12.87 |
| 新版 + Q4_K 新排布 | MTP | [38.18](rows-engine/run-duo-mtp.json) | [39.40](rows-engine/rev-duo-mtp.json) | 38.78 | 1.173 | 13.01 |

优化后普通模式的合并输出速度提高约 10.4%，MTP 提高约 6.1%。MTP 的两题总耗时从 13.47 秒降到 12.87 秒，首词平均多等约 23 毫秒。与新版普通模式相比，写作归纳开 MTP 的两题总耗时相近。两轮样本不能代表所有提示。独立对照使用开发期的替换对象，正式 App 另加了广播因子和输出共用内存时的回退检查。

## 距离 200 token/s 的差距

独立程序两轮新版 MTP 的四个长回答共调用主模型 516 次。按[正序](rows-engine/run-fast-mtp.json)和[逆序](rows-engine/rev-fast-mtp.json)记录，主模型验证阶段共 19.085 秒，平均每次 37.0 毫秒。草稿阶段共 1.913 秒。计时还包含采样、状态维护和可能的结束决策，与首尾可见 token 的区间略有差别。

当前 MTP 每轮只提出一个额外候选。即使每轮都能给出两个可见 token，200 token/s 也要求整轮耗时不超过 10 毫秒。按这组写作归纳的 824 个间隔和 516 次调用粗估，平均每轮只有约 8 毫秒。单独消除草稿开销远远不够。继续优化要缩短主模型的批量计算时间，或使每次主模型验证能确认更多可见 token。

## 模拟器 App 复测

[测试脚本](../../Scripts/benchmark-app-mtp.sh)使用安装在模拟器的 Debug App，先跑一轮[固定种子的普通聊天](rows-app/app-mtp-warm.json)，再运行 12 次温度 0 的长回答测试。每次启动包括一道算术和两道长题。第一轮单列，第二、三轮调换模式和任务顺序。合并输出速度只计每道长题中第一个可见 token 到最后一个可见 token 之间的时间和间隔。输入速度用包含模板的输入数除以预填充时间。首词和总耗时的口径与上表相同。峰值取两轮进程峰值的均值，不含大部分文件映射页。

| 任务与模式 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 输出 token/s | 输入 token/s | 首词秒 | 总耗时秒 | 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程，普通 | [31.03](rows-app/app-mtp-code-plain-1.json) | [32.21](rows-app/app-mtp-code-plain-2.json) | [35.60](rows-app/app-mtp-code-plain-3.json) | 33.82 | 73.98 | 0.856 | 16.79 | 1582.6 |
| 编程，MTP | [37.31](rows-app/app-mtp-code-mtp-1.json) | [34.08](rows-app/app-mtp-code-mtp-2.json) | [42.31](rows-app/app-mtp-code-mtp-3.json) | 37.75 | 59.94 | 1.060 | 15.63 | 1658.9 |
| 写作归纳，普通 | [26.64](rows-app/app-mtp-writing-plain-1.json) | [34.22](rows-app/app-mtp-writing-plain-2.json) | [35.95](rows-app/app-mtp-writing-plain-3.json) | 35.06 | 75.45 | 1.134 | 14.05 | 1587.7 |
| 写作归纳，MTP | [35.05](rows-app/app-mtp-writing-mtp-1.json) | [34.97](rows-app/app-mtp-writing-mtp-2.json) | [36.42](rows-app/app-mtp-writing-mtp-3.json) | 35.68 | 71.73 | 1.199 | 13.99 | 1663.1 |

- 编程共 1,020 个连续生成间隔，命中 494/522 个候选（94.64%）。相对普通模式，输出速度变化 +11.63%，两题总耗时变化 -6.92%，峰值占用变化 +76.3 MiB。
- 写作归纳共 824 个连续生成间隔，命中 312/514 个候选（60.70%）。相对普通模式，输出速度变化 +1.76%，两题总耗时变化 -0.46%，峰值占用变化 +75.3 MiB。

上述 39 条 App 记录均与之前保存的同题回答、输入输出数和采样 ID 逐项一致。编程任务的两道长回答都到达 256 的上限，未评估生成代码的可运行性。[引擎回归](rows-regression.txt)另覆盖多轮上下文、截断、停止、恢复和内存降档。[内核测试](rows-tests.txt)包含路由并列、广播因子重叠、非整齐行数及线程数、不同批次下的逐位对比。

## 新旧 App 都开启 MTP 的交替对照

为了区分 MTP 本身的收益和本轮算子修改的收益，另做了一次[交替安装测试](../../Scripts/benchmark-app-rows.sh)。使用相同的模拟器数据容器和权重，顺序为上版、新版、新版、上版。每次安装都对比构建文件与实际安装文件，记录[二进制校验值](rows-ab/versions.txt)。前两组先测编程再测写作，后两组反过来。每套题都重新启动应用。24 条回答均通过逐词元对照，同一任务的候选数和命中数保持一致。这里保留两轮全部长回答，按总间隔数和总解码时间合并。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [24.47](rows-ab/prior-code-1.json) | [40.31](rows-ab/prior-code-2.json) | 30.46 | 2.047 | 20.84 |
| 编程 | 新版 | [39.33](rows-ab/rows-code-1.json) | [43.70](rows-ab/rows-code-2.json) | 41.40 | 0.919 | 14.16 |
| 写作归纳 | 上一版 | [30.50](rows-ab/prior-writing-1.json) | [33.39](rows-ab/prior-writing-2.json) | 31.88 | 1.436 | 15.84 |
| 写作归纳 | 新版 | [36.50](rows-ab/rows-writing-1.json) | [36.77](rows-ab/rows-writing-2.json) | 36.63 | 1.188 | 13.66 |

这批新版记录的合并输出分别是 41.40 和 36.63 token/s。上一版首次编程时第一道长题等待首词 4.765 秒，连续输出只有 18.4 token/s，第二轮两道编程题合并已回到 40.31 token/s。新旧两组的首轮启动和文件缓存条件无法保证相同，不能把两轮合并差值都归因于代码。仅比较各自第二轮，新版编程为 43.70 对 40.31，写作归纳为 36.77 对 33.39。两轮不足以确认长期增幅。与[历史上版](MappedMTP.md)的 41.35 和 35.94 相比，新版也未表现出同样大的差距。

## 复现

在项目根目录离线核对已保存的原始记录。

```bash
python3 -B Tests/VerifyRowKernels.py Docs/Measurements/rows-engine
python3 -B Tests/VerifyAppMTP.py Docs/Measurements/rows-app
python3 -B Tests/VerifyRowKernels.py --app Docs/Measurements/rows-ab
```

已有模型、支持 I8MM 的 Mac 和已启动的模拟器时，可以重新构建并测试。以下命令仅安装到模拟器。若模拟器尚未导入模型，将 `Scripts/simulator.sh` 改成 `Scripts/simulator.sh qwen4`。

```bash
Scripts/build-llama.sh iphonesimulator
Scripts/check-simulator.sh
QWEN_CHECK_LANE=1 Scripts/check-pair.sh
Scripts/simulator.sh
Scripts/benchmark-app-mtp.sh
Scripts/check-app-mtp.sh
```

单独对照解码时，构建后运行 `Scripts/benchmark-mtp.sh 256`。上版使用 `QWEN_SIM_ROWS=0 Scripts/build-llama.sh iphonesimulator`，新版使用默认构建，四字节布局使用 `QWEN_SIM_LANE=1 Scripts/build-llama.sh iphonesimulator`。每次先另存 `.build/sim-mtp-256-{baseline,mtp}.json`。切换构建仅更新模拟器静态库，已安装 App 需要重新构建安装才会切换。

若要交替测量两个 App，先用 `QWEN_SIM_ROWS=0` 构建模拟器静态库，运行 `Scripts/simulator.sh` 后将生成的 `Nuvex.app` 另存。重新构建默认静态库和模拟器 App，再执行下列命令。脚本会依次在同一模拟器安装两个版本并在结束时恢复第二个版本。两个路径都应指向模拟器的 Debug 包。

```bash
Scripts/benchmark-app-rows.sh /path/to/previous/Nuvex.app .build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app
```
