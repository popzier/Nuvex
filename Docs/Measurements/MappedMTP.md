# 直接映射预测层专家权重

在 M2 Pro、32 GB、iOS 17.2 arm64 模拟器上使用 Qwen4-35B-A3B。原有两片 GGUF 保持不变，预测层仍来自模型本身。这里的速度和内存只反映模拟器的宿主环境。本轮没有改动手机上的应用、模型或真机静态库。

**启用 MTP 后，编程题的连续输出从 34.28 提高到 41.35 token/s，写作归纳从 34.48 提高到 35.94 token/s。** 编程题的额外进程峰值占用从之前约 503 MiB 降到约 73 MiB。首词平均多等 54 ms 和 116 ms。编程输出平均每个间隔仍需 24.2 ms，距离 200 token/s 所需的 5 ms 还有明显差距。

在「推理设置」选择内置 Qwen4 的「CPU + 权重重排」，将温度设为 0，开启「多词元预测（MTP）」。本次使用 8 线程。该选项默认关闭，遇到内存告警降档或切换到非零温度时会暂停。

## 为什么少了 432 MiB

MTP 默认关闭。开启后引擎还需加载第 40 层的内置 NextN 预测头。该层的路由专家权重为 Q4_K，原先引擎加载时会为 gate、up、down 三个张量各新建一份重排后的内存副本。每个张量有 256 个专家，每个专家有 2,048 × 512 个权重。每 256 个权重占 144 字节，因此每份副本需要 144 MiB。

[模拟器补丁](../../Scripts/Native/mtp-mapped.patch)同时核对层名、投影名称、量化类型和矩阵形状，保留这三个张量原始的文件映射，解码时根据实际路由读取。它不预测或删减专家，不改变权重精度。共享专家、密集投影和主网络仍用原来的布局。对照[原始清单](mtp-layout-repack-tensors.txt)和[新库清单](mtp-layout-mapped-tensors.txt)，实际重排张量从 428 个变为 425 个，仅这三项不同。MTP 的 CPU_REPACK 权重缓冲区从 1,802.27 降到 1,370.27 MiB。未开启 MTP 时是 1,344.95 MiB。

432 MiB 描述的是权重缓冲区容量。进程占用还受上下文、临时区和分配器影响。常驻内存另包含映射文件页。上述优化不会缩小 12.63 GB 的下载文件，也无法据此推算手机上实际的缺页开销。

## 模拟器 App 对照

[测量脚本](../../Scripts/benchmark-app-mtp.sh)与[接入 MTP 的第一版](AppMTP.md)相同。Debug 构建，8 线程，CPU 权重重排，温度 0，生成上限 256。先用[固定种子普通聊天](mapped-app/app-mtp-warm.json)预热，再测三轮。第 1 轮普通 → MTP，先编程后写作归纳。第 2 轮逆序，第 3 轮按第 1 轮顺序重复。两种模式都单列首轮，后两轮按实际连续生成间隔和时间合并。初次进程加载和算术题不计入速度。输入是两道长题的总输入数除以读取提示的总时间。首词为两道长题的平均等待，总耗时为每轮两道长题从提交到结束的总秒数再取均值。进程峰值取后两轮的均值。

| 任务与模式 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 输出 token/s | 输入 token/s | 首词秒 | 总耗时秒 | 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程，普通 | [22.17](mapped-app/app-mtp-code-plain-1.json) | [34.86](mapped-app/app-mtp-code-plain-2.json) | [33.72](mapped-app/app-mtp-code-plain-3.json) | 34.28 | 75.20 | 0.844 | 16.57 | 1582.3 |
| 编程，MTP | [40.32](mapped-app/app-mtp-code-mtp-1.json) | [41.34](mapped-app/app-mtp-code-mtp-2.json) | [41.35](mapped-app/app-mtp-code-mtp-3.json) | 41.35 | 71.31 | 0.898 | 14.13 | 1655.2 |
| 写作归纳，普通 | [32.35](mapped-app/app-mtp-writing-plain-1.json) | [33.90](mapped-app/app-mtp-writing-plain-2.json) | [35.08](mapped-app/app-mtp-writing-plain-3.json) | 34.48 | 77.58 | 1.102 | 14.18 | 1581.6 |
| 写作归纳，MTP | [35.30](mapped-app/app-mtp-writing-mtp-1.json) | [35.91](mapped-app/app-mtp-writing-mtp-2.json) | [35.96](mapped-app/app-mtp-writing-mtp-3.json) | 35.94 | 70.60 | 1.218 | 13.95 | 1658.1 |

- 编程共 1,020 个连续生成间隔，命中 494/522 个候选（94.64%）。相对普通模式，输出速度变化 +20.61%，两题总耗时变化 -14.69%，峰值占用变化 +72.9 MiB。
- 写作归纳共 824 个连续生成间隔，命中 312/514 个候选（60.70%）。相对普通模式，输出速度变化 +4.22%，两题总耗时变化 -1.65%，峰值占用变化 +76.5 MiB。

所有 39 条独立的 App 记录逐项对照题目、回答、输入输出数量和采样 ID，包括结束符。编程题为 Swift 环形缓冲区和 Python 时间区间合并，均达到 256 个词元上限，未测试生成代码能否运行。交错测试中同题的输出与[主模型基准](sim-state-code-baseline.json)和[写作归纳基准](sim-state-single-1.json)一致。[引擎回归记录](app-mtp-mapped-regression.txt)另覆盖多轮前缀复用、预测失败、截断、停止、恢复和降档。

## 独立进程单项对照

在正式接入前，另用同一份 [Swift 引擎](../../Backends/LlamaCpp/Apple/LlamaCppBackend.swift) 和[测量程序](../../Tests/PredictionMemory.swift)比较这三块权重的存放方式。两组均开启 MTP，顺序为重排、映射、映射、重排。原型按矩阵形状与格式选择，正式库进一步限定了张量名称。两者实际跳过的都是这三个张量。编程组只有 2 个长回答，不能把差异推广到所有会话。此表的首词时间仅取首道算术题，包含模型加载。进程占用和常驻内存在最后一题结束时读取，不是运行期间的峰值。

| 布局 | 第 1 轮输出 | 第 2 轮输出 | 合并 token/s | 首题首词秒 | 三题总秒 | 进程占用 MiB | 常驻 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 三块重排 | [44.80](mtp-layout-repack-1.json) | [42.74](mtp-layout-repack-2.json) | 43.74 | 1.689 | 15.32 | 2059.3 | 9881.4 |
| 三块映射 | [45.51](mtp-layout-mapped-1.json) | [45.93](mtp-layout-mapped-2.json) | 45.72 | 1.418 | 14.38 | 1595.4 | 9422.8 |

两种布局各有 1,020 个连续输出间隔，命中 494/522 个候选。映射方案首题首词平均提前 0.271 秒。两个独立程序的合并速度差约 4.5%，样本量与文件缓存不足以证明稳定提速。这里保留映射方案的主要依据是省去了三份副本，且输出一致。

## 复测

本页为[专家计算与路由优化](Rows.md)之前的结果。要复现本页的算子实现，构建模拟器静态库时加上 `QWEN_SIM_ROWS=0`。

在项目根目录离线核验已有记录。

```bash
python3 -B Tests/VerifyAppMTP.py Docs/Measurements/mapped-app
python3 -B Tests/VerifyPredictionMemory.py
```

在有 I8MM 的 Mac 和已启动的模拟器上执行全流程。需要已校验的主模型两片，MTP 无额外草稿下载。最后一条命令重新编译两种独立布局，自动对比重排张量名称，不覆盖已安装的 App。

```bash
Scripts/build-llama.sh iphonesimulator
Scripts/check-simulator.sh
Scripts/check-app-mtp.sh
Scripts/simulator.sh qwen4
Scripts/benchmark-app-mtp.sh
Scripts/benchmark-mtp-mapping.sh
```

如要回到[重排全部预测层专家的版本](AppMTP.md)，用 `QWEN_SIM_MTP_MAP=0 Scripts/build-llama.sh iphonesimulator` 重新构建并安装模拟器版。独立实验中显式替换密集投影计算对象的对照程序会沿用其各自的布局。
