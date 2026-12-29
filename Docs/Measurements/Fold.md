# Qwen4 专家解包、三值权重与 App 停止响应

2026-12-27，M2 Pro 32 GB，iOS 17.2 arm64 模拟器。以[八线程构建](Team.md)为对照。Qwen4-35B-A3B 仍使用两个合计 12.63 GB 的 GGUF 分片，llama.cpp b13721，CPU 重排、8 线程、温度 0、上下文 1024、24 个草稿词表区间、最多三个动态候选和完整主模型词表。没有改动手机或增加模型文件。

**结果**　模拟器实验 App 两轮合并，编程 58.47 token/s，写作归纳 43.59 token/s。编程比同批上一版慢 0.8%，写作归纳提高 14.5%，但旧版首轮写作偏慢，不能据此推断日常提速幅度。独立引擎对照没有显示跨任务稳定提升，尚未达到 200 token/s。新版实验 App 已留在模拟器，保留原有设置，未开启额外权重缓存。常规构建和 iPhone 沿用原有推理路径。

## 完整 App

两版都使用 Debug 配置。先用上一版做[编程预热](fold-app/warm.json)，按[旧、新、新、旧](fold-app/versions.txt)交替安装。第一轮先编程、再写作，第二轮反序。每个题组启动一次，先检查一道算术题，再回答两道长题。每版每轮的编程输入 61、62 个 token，各输出 256 个。写作归纳输入 37、130 个，输出 158、256 个。预热和算术题不计入速度。每题按首个至末个可见词元的间隔数和时间合并，编程每轮 510 个间隔，写作归纳每轮 412 个。输入速度只含提示处理。首词时间按题平均，两题总秒按轮平均。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [58.51](fold-app/prior-code-1.json) | [59.34](fold-app/prior-code-2.json) | 58.92 | 0.918 | 10.50 | 69.58 | 672/746 |
| 编程 | 新版 | [58.62](fold-app/rows-code-1.json) | [58.33](fold-app/rows-code-2.json) | 58.47 | 0.902 | 10.55 | 70.77 | 672/746 |
| 写作归纳 | 上一版 | [34.34](fold-app/prior-writing-1.json) | [42.73](fold-app/prior-writing-2.json) | 38.08 | 1.492 | 13.85 | 57.31 | 320/522 |
| 写作归纳 | 新版 | [42.79](fold-app/rows-writing-1.json) | [44.41](fold-app/rows-writing-2.json) | 43.59 | 1.237 | 11.96 | 69.37 | 320/522 |

上一版写作归纳首次为 34.34，反向复测回到 42.73。第二轮新版的 44.41 比上版快 3.9%。编程组两轮的变化方向不同，上一版的第二轮更快。新版同时改了专家计算和停止检查，不能据此分配单项收益。运行在 Mac 模拟器，结果不适用于真机。

[新版 Swift 引擎](../../Backends/LlamaCpp/Apple/LlamaCppBackend.swift)仅在特殊模拟器构建中，将[停止信号](../../Scripts/Native/Fold/WorkerStop.c)从 Swift 加锁回调换成独立的单向原子标记。主模型和预测层共享同一次请求的标记。回调解除前一直持有标记。原实现中，注册任意回调会禁止某些小算子合并。现在[仅对这个无副作用的回调放行](../../Scripts/Native/Fold/poll.patch)，在每组操作后检查取消。连续小操作的检查间隔最多为八个计算节点，卷积和 SiLU 作为一组。保留输出事件前后的取消检查。其他回调不变。[回归记录](fold-engine/app-checks.txt)覆盖多候选取消后的上下文重建和内存降档。没有测量停止按钮的响应延迟。

## 独立引擎

三种构建均从空会话开始。上版为上一轮的线程实验构建，新内核包含下列三种直接计算优化，第三组在新内核上另配 256 MiB 临时缓存。独立程序没有界面和 App 的停止回调。先分别[带缓存预热](fold-engine/fold-chat-warm.json)和[旧版预热](fold-engine/base-chat-warm.json)，按表内顺序正序、反序各跑一次。每次进程独立。速度不含预热、首词等待或结束符，含生成中发生的权重转换。验证 ms/批含采样与回退。缓存数字为每轮两道长题合计，两轮相同。

| 长答 | 版本 | 首轮 | 次轮 | 合并输出 token/s | 验证 ms/批 | 两题总秒 | 命中/查询 | 新转换 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上版 | [64.31](fold-engine/base-code-1.json) | [63.84](fold-engine/base-code-2.json) | 64.07 | 40.33 | 9.80 | — | — |
| 编程 | 新内核 | [64.77](fold-engine/all-code-1.json) | [63.38](fold-engine/all-code-2.json) | 64.07 | 40.39 | 9.74 | — | — |
| 编程 | 新内核与缓存 | [63.42](fold-engine/fold-code-1.json) | [65.62](fold-engine/fold-code-2.json) | 64.50 | 40.18 | 9.70 | 30992/69164 | 1557 |
| 写作归纳 | 上版 | [47.78](fold-engine/base-chat-1.json) | [47.01](fold-engine/base-chat-2.json) | 47.39 | 32.06 | 11.14 | — | — |
| 写作归纳 | 新内核 | [44.57](fold-engine/all-chat-1.json) | [45.17](fold-engine/all-chat-2.json) | 44.87 | 33.89 | 11.51 | — | — |
| 写作归纳 | 新内核与缓存 | [47.63](fold-engine/fold-chat-1.json) | [44.02](fold-engine/fold-chat-2.json) | 45.75 | 33.12 | 11.32 | 40385/74472 | 1467 |

新内核的编程速度与上版相同，写作归纳下降约 5.3%。加缓存后，编程比上版快约 0.7%，写作归纳仍慢约 3.5%。只有两轮，方向也有变化，尚无稳定整模增益。选容量时的探索性测量有一次与其他计算重叠，所有探索轮次均未纳入表格。上述正式计时串行运行。

## 哪些操作发生了变化

- [IQ1_S](../../Scripts/Native/Fold/iq1.patch) 在一至三路计算中将高位字段的符号扩展保留至提取索引时再掩码，保留四路路径。[单线程微测](fold-engine/iq1.txt)中，16,384 行权重、单路下每个 256 值块从 7.268 降到 6.914 ns。
- [IQ2_XXS](../../Scripts/Native/Fold/iq2.patch) 在两个输入命中同一专家时，交错输入，一次 I8MM 运算计算两路输入和两行权重。每次调用额外使用最多 4 KiB 临时空间。奇数尾行和缺少 I8MM 的目标沿用原路径。[单线程微测](fold-engine/xxs.txt)中，完整专家的双路 down 每块从 12.280 降至 10.736 ns。
- [IQ2_XS](../../Scripts/Native/Fold/IQ2XSMulti.h) 在最后 8 层的 down 投影中，将三路与四路改为共享一次格点、符号和比例解包。[单线程微测](fold-engine/xs.txt)中，轮换 48 块、每块 256 行时，三路从 12.766 降至 8.687 微秒，四路从 14.188 降至 11.246 微秒。
- [三值缓存](../../Scripts/Native/Fold/Ternary.h)仅处理前 24 层的 IQ1_S gate 和 up。原始值为三值格点 q、修正符号 s 和倍率 m。利用 m(8q+s) = sm(8sq+1)，把 sq 用两位存储，将符号移入倍率。四个输出通道共用一组点积，单独加上输入和。256 个权重连同比例从[上次实验](Expand.md)的 144 字节缩至 76 字节，原始文件中的压缩块只占 50 字节。每对矩阵缓存占 608 KiB，原量化权重只读。[单线程微测](fold-engine/ternary.txt)未计入首次转换时，128 块轮换下四路约快 1.58 倍。每行转换本身需要约 88 ns。

这些微测只衡量局部计算，不含真实问题的专家命中、线程等待、文件调页和其他层。所有路径保持主模型的实际专家选择和每块浮点累加顺序。

## 回收与正确性

使用 256 MiB 预算，含元数据，共有 430 个槽位。按层分配，每批保护所有当前已命中的槽位。频次按专家在本批中出现的次数累加，每 32 批后减半。累计到 4 才允许填入，单层单批最多填两组。替换需要超过被替换项的频次至少 4 次。单位置验证、提示和草稿均旁路。只在同一线程池已经完成推理并同步后执行回收。

- [直接解除映射](fold-engine/fold-code-drop.json)在第 130 和 128 个可见词元之后各释放 255.31 MiB 已填数据，耗时 2.854 和 2.668 ms。随后用原权重继续回答。
- [强制清空](fold-engine/fold-code-empty.json)在相同位置请求清空可回收区域，耗时 12.946 和 9.649 ms。再生成至少 64 个词元后恢复，旧槽全部失效，重新填入。两次操作均只针对实验缓存。这些数据不说明 iPhone 在游戏负载下的表现。

[数值和计算图检查](fold-engine/checks.txt)包含 76,400 个三值路径输出，IQ1_S、IQ1_M 与 IQ2 单路及多路检查，以及 2 至 4 行的真实 40 层专家路由回放。后者用实际模型权重和合成激活，共核对 294,912,000 个 FP32 值，包含准入阈值、满槽保护、替换、暂停和清空后恢复。内核测试、独立进程计时及 App 计时分开报告。只用正式测量统计速度。App 的预热和引擎功能回归有其他校验任务并行，不能作为速度对照。

[停止回调专项测试](fold-engine/stop.txt)覆盖已设置停止标记，以及在融合操作执行中由另一线程发送停止信号。核对计算图返回取消状态，且后继加法的输出仍为初始值。独立测量中的每次生成都核对了普通解码基准的 ID，并使用[回放验证器](../../Tests/VerifyFold.py)和已记录的逐层路由重算查询、填入、命中、替换与已用字节。两组各三题，每版两轮，完整 App 与同版本独立程序共对照 24 对回答，每端 3,712 个可见 ID。

## 距离 200 token/s 的计算量

[主片表头](fold-engine/weights.json)给出的稠密权重合计 1,569,460,736 字节。沿用普通动态三候选的[编程路由](expert-routes/code.txt)和[写作归纳路由](expert-routes/chat.txt)，把主模型的稠密权重每个验证批次计一次，专家权重按每批每层被实际选中的专家去重计一次。将总字节数分别除以验证耗时和目标可分配的验证时间，后者等于可见间隔数除以 200 再扣掉实测草稿时间。下表取未启用缓存的新内核。单位 MB 和 GB 使用十进制。

| 新内核 | 稠密 MB/间隔 | 专家 MB/间隔 | 实测验证折算 GB/s | 目标折算 GB/s | 验证预算 ms/批 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 编程 | 535.46 | 163.18 | 50.70 | 220.30 | 9.30 |
| 写作归纳 | 967.58 | 213.28 | 56.51 | 334.95 | 5.72 |

这是按逻辑权重体积折算的处理速度，不等于内存总线或闪存带宽。未单独估算缓存行复用、激活、嵌入查表及硬件访存放大。沿用此命中率和草稿开销时，编程验证平均每批 40.39 ms，写作归纳 33.89 ms，都显著高于各自预算。在这两组题里，稠密权重占每个输出间隔逻辑读取总量的 77% 和 82% 左右。下一步应优先减少稠密权重的反复处理，或增加一次主模型验证产生的有效词元数。

## 复测

在已导入模型并准备好 b13721 模拟器静态库的 Apple Silicon Mac 上运行。如有多台模拟器，先导出 SIMULATOR_ID。以下命令各行按顺序执行。最后一组会交替安装两个实验 App，结束时保留第二个构建。

```bash
set -eo pipefail
old=$(QWEN_DEPTH_TEAM=all Scripts/check-depth.sh | tee /dev/stderr | tail -1 | awk '{print $NF}')
new=$(Scripts/check-fold.sh "$old" | tee /dev/stderr | tail -1 | awk '{print $NF}')
Scripts/benchmark-fold.sh "$old" "$new"
Scripts/build-depth-app.sh "$old"
current=$(Scripts/check-fold-app.sh "$old" "$new" | tee /dev/stderr | tail -1 | awk '{print $NF}')
prior="$old/DD/Build/Products/Debug-iphonesimulator/Nuvex.app"
xcrun simctl install "${SIMULATOR_ID:-booted}" "$prior"
SIMCTL_CHILD_QWEN_BENCH_SUITE=code SIMCTL_CHILD_QWEN_BENCH_MTP=1 Scripts/benchmark-simulator.sh qwen4 repack 8 256
QWEN_ROW_DRAFT=24 QWEN_ROW_DEPTH=both Scripts/benchmark-app-rows.sh "$prior" "$current"
python3 -B Tests/VerifyFold.py Docs/Measurements/fold-engine Docs/Measurements/fold-app
```
