# Qwen4 多候选验证中的共享输入

2026-12-27，在 32 GB M2 Pro 上运行 iOS 17.2 arm64 模拟器和完整的 12.63 GB Qwen4-35B-A3B。沿用[专家解包实验](Fold.md)的 llama.cpp b13721，CPU 权重重排、8 线程、温度 0、上下文 1024，内置 MTP 预测层最多生成三个候选。草稿计算 24 个动态词表区间和末尾特殊词元，主模型检查完整的 248,320 项词表。实验只替换模拟器的稠密投影对象。没有改动 GGUF、iPhone 静态库、手机 App 或默认构建。

**结论**　保留上一版模拟器 App。相同题组的编程和写作归纳输出为 58.37、39.27 token/s。共享输入实验分别为 39.89、36.15 token/s。耗时波动很大，独立引擎两组也有回退，暂不启用这项改动。没有达到 200 token/s。

## 修改内容

参考 [MobiInfer](Lookahead.md) 的投机解码，把多个候选放进同一批次后，同一输入可以被多个输出分块复用。之前，宽投影最多分 32 个任务，每个任务都重新交错排好输入。本轮在[现有重排算子](../../Scripts/Native/Stream/shared.patch)中加入三项改动。

- [共享输入](../../Scripts/Native/Stream/Shared.h)由 8 个工作线程按输入维度分工。每人只量化自己持有的块，处理该块的所有行，写入本次矩阵乘的工作区。复用已有同步点，下一节点就能回收空间。最多需要 37,903 字节，包含对齐余量。容量不足时整组走原路径。
- 输入宽度小于 2,048 的矩阵保留旧路径。部分较窄的输出固定分给 8 个线程处理，大于 2,048 列仍使用 32 个动态任务。单词元解码、权重格式和专家计算不变。
- 三行 Q5_K 的[最后一行](../../Scripts/Native/Stream/Third.h)使用 SDOT，同一次处理四列。前两行保持 I8MM，原有缩放与偏置运算顺序不变。

[回归测试](stream-engine/checks.txt)覆盖 1,080 次计算图运行、7,588,480 个逐位相等的 FP32 输出，包括不均匀的 9 块划分和 32 块边界。App 推理入口还测试中途取消、多轮复用和内存降档。

## 量化投影回放

[回放程序](../../Tests/ReplayDense.cpp)按[实际四行验证图](team-engine/team.txt)的顺序，读取 413 个真实矩阵，共 1,410,285,568 字节。输入为可重复的合成浮点数，包含全零块。所有矩阵各自拥有独立输入和输出。先核对全部结果、分派次数、错位地址和容量不足时的回退，再交替执行 24 轮。下表为全部 413 个投影合计时间的中位数，单位为毫秒。每个单元格依次为原版和实验版。单独分组的计时不再加到全图里。

| 输入行数 | 使用共享打包的矩阵数 | [首次回放](stream-engine/rehearsal.txt) | [重建后回放](stream-engine/dense.txt) | 重建后实验版较快的轮次 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 161 | 13.320 → 13.197 | 13.947 → 13.549 | 14/24 |
| 3 | 261 | 15.500 → 15.772 | 14.301 → 14.039 | 20/24 |
| 4 | 161 | 14.925 → 15.062 | 17.964 → 17.032 | 18/24 |

回放对比同一测试二进制里的两条分支。新版同时改动了打包、任务划分、三行内核。三、四行两次重测方向相反，无法将整模收益归因于其中任何一项。

## 独立引擎

先分别用 64 个词元上限[预热实验版](stream-engine/all-chat-warm.json)和[预热对照版](stream-engine/base-chat-warm.json)。随后编程、写作归纳各按旧、新、新、旧的顺序独立启动。排除预热和单词元算术题，每组按两轮从首个到末个可见词元的总间隔数除以解码时间。验证耗时包含主模型计算、采样、状态保存与拒绝时的回退。两版的输出 ID、草稿提案、逐层命中和回退次数均一致。

| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [63.15](stream-engine/base-code-1.json) | [65.55](stream-engine/base-code-2.json) | 64.33 | 2.44 | 40.33 | 672/746 |
| 编程 | 新版 | [59.30](stream-engine/all-code-1.json) | [59.04](stream-engine/all-code-2.json) | 59.16 | 2.58 | 44.00 | 672/746 |
| 写作归纳 | 上一版 | [47.60](stream-engine/base-chat-1.json) | [46.24](stream-engine/base-chat-2.json) | 46.91 | 2.34 | 32.33 | 320/522 |
| 写作归纳 | 新版 | [45.03](stream-engine/all-chat-1.json) | [46.52](stream-engine/all-chat-2.json) | 45.76 | 2.50 | 33.00 | 320/522 |

编程下降 8.0%，写作归纳下降 2.5%。两轮中只在第二次写作归纳上超过旧版，差值 0.28 token/s。单项算子加速没有带来稳定的整模提升。

两轮编程共 1,020 个可见输出间隔，草稿花费 1.926 秒。若命中率和草稿速度不变，200 token/s 留给 348 批验证的平均时间至多为 9.12 ms，实测 44.00 ms。写作归纳为 824 个间隔，草稿 1.306 秒，共 508 批，平均可用 5.54 ms，实测 33.00 ms。仅把上表重建后量化投影的中位数按验证行数加权，两组已分别约为 15.32 和 13.54 ms/批。写作的两批单行未计入投影估算。合成输入与连续生成的缓存状态有差别，不能用这一估算确定硬件极限。

## 完整 App

两版均为 Debug 构建。先用上一版做一次[单独预热](stream-app/warm.json)，两道编程题为 22.14 和 41.59 token/s，均不计入正式结果。四轮安装顺序为[旧、新、新、旧](stream-app/versions.txt)。第一轮每版都先编程后写作，第二轮调换任务顺序。每版每轮编程两题输入 61 和 62 个 token，输出各 256 个。写作归纳输入 37 和 130 个，输出 158 和 256 个。单字算术核对不计速。首词按题平均，输入速度只计提示处理，输出速度按所有可见输出间隔和解码时间汇总。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 上一版 | [58.73](stream-app/prior-code-1.json) | [58.02](stream-app/prior-code-2.json) | 58.37 | 0.919 | 10.58 | 69.55 | 672/746 |
| 编程 | 新版 | [52.39](stream-app/rows-code-1.json) | [32.21](stream-app/rows-code-2.json) | 39.89 | 1.285 | 15.38 | 49.20 | 672/746 |
| 写作归纳 | 上一版 | [35.49](stream-app/prior-writing-1.json) | [43.95](stream-app/prior-writing-2.json) | 39.27 | 1.440 | 13.41 | 59.43 | 320/522 |
| 写作归纳 | 新版 | [38.13](stream-app/rows-writing-1.json) | [34.36](stream-app/rows-writing-2.json) | 36.15 | 1.468 | 14.38 | 58.35 | 320/522 |

[核对脚本](../../Tests/VerifyStream.py)检查了独立引擎与 App 的 24 对回答，每端 3,712 个可见 token 逐项相同。旧版写作首轮偏慢。实验版编程第二轮的 Swift 题从 56.26 降至 26.60 token/s，提示处理也从 71.53 降至 33.69 token/s。两轮数据受调度和运行状态影响，无法把下降幅度完全归于内核。已将上一版重新安装到模拟器，[复原后的动态库摘要](stream-app/restored.txt)与两轮旧版一致。

## 复测

先按[八线程实验](Team.md)构建 `QWEN_DEPTH_TEAM=all Scripts/check-depth.sh`，其输出目录记为 `$team`。再运行 `Scripts/check-fold.sh "$team"`，其输出目录记为 `$fold`。本页计时不启用额外的专家展开缓存。

```bash
Scripts/check-stream.sh "$team" "$fold"
# 上条命令第一行的目录记为 $stream
Scripts/benchmark-verification.sh --depth "$stream/control" "$stream"
Scripts/check-fold-app.sh "$team" "$fold"
Scripts/check-fold-app.sh "$team" "$fold" "$stream"

# 两次构建输出的 .app 路径分别记为 $prior 和 $current
QWEN_ROW_DRAFT=24 QWEN_ROW_DEPTH=both Scripts/benchmark-app-rows.sh "$prior" "$current"

# 复核归档的 413 个投影、独立引擎和 App
python3 -B Tests/VerifyStream.py Docs/Measurements/stream-engine Docs/Measurements/stream-app
python3 -B -m unittest discover -s Tests -p 'Test*.py'
```

测试脚本只操作已启动的模拟器。脚本保留偏好设置，交替安装对照和实验 App，并在测完后留下传入的第二份构建。需要恢复第一份时运行以下命令。

```bash
xcrun simctl install "${SIMULATOR_ID:-booted}" "$prior"
xcrun simctl launch --terminate-running-process "${SIMULATOR_ID:-booted}" com.example.Nuvex
```
