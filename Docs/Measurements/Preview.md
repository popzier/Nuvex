# 模拟器 App 的对话刷新与页面调入

在[专家矩阵实验](Matrix.md)中，独立程序与 App 的收益不同。同一程序两次运行的页面调入次数也差别很大。本次回到[索引共享版](Selection.md)，只对比两种流式回答的界面更新方式。两版链接同一组原生目标文件，分别构建 Debug App，安装顺序为[逐次、合并、合并、逐次](preview-app/versions.txt)。硬件为 M2 Pro 32 GB，运行 iOS 17.2 arm64 模拟器，2026-12-27。

**模拟器保留[合并更新的实验版](preview-app/installed.txt)**。两组长答合计 1,844 个可见输出间隔，合并速度从 45.30 提至 49.68 token/s，中间文本更新从 1,852 次降至 702 次，减少 62.1%。中文写作归纳两轮均快，编程两轮均慢。两版页面调入次数不同，不能认定合并更新带来稳定的解码加速。常规构建不启用该选项，未改动真机安装或本地权重。

8 对同题、同轮长答中，有 7 对页面调入次数不同，其中 5 对调入更多的版本用时更长。差异最大的两组出现在第一轮。编程合并版调入 18,847 次，逐次版 192 次。写作归纳逐次版调入 31,830 次，合并版 0 次。第二轮两版调入次数均在 400 以内，编程各为 58.82、58.14 token/s，写作归纳各为 39.54、45.91 token/s。

## 输入与输出

完整的本地 Qwen4-35B-A3B、llama.cpp b13721、CPU 权重重排、8 线程、1,024 上下文、温度 0。两版均由内置 MTP 根据命中率和分差动态提出 1 至 3 个候选，草稿投影计算 24 个词表区间与末尾特殊词元。主模型检查完整词表。编程题输入 61、62 个词元，均输出 256 个。中文写作与归纳输入 37、130 个，输出 158、256 个。

| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 | 输入 token/s | 草稿命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 逐次 | [59.45](preview-app/prior-code-1.json) | [58.82](preview-app/prior-code-2.json) | 59.13 | 1.100 | 10.83 | 57.77 | 672/746 |
| 编程 | 合并 | [49.25](preview-app/rows-code-1.json) | [58.14](preview-app/rows-code-2.json) | 53.33 | 0.957 | 11.48 | 66.61 | 672/746 |
| 写作归纳 | 逐次 | [31.59](preview-app/prior-writing-1.json) | [39.54](preview-app/prior-writing-2.json) | 35.12 | 1.797 | 15.38 | 47.39 | 320/522 |
| 写作归纳 | 合并 | [45.71](preview-app/rows-writing-1.json) | [45.91](preview-app/rows-writing-2.json) | 45.81 | 1.200 | 11.43 | 71.60 | 320/522 |

按每组两道长答从首词到末词的可见输出间隔数除以总解码时间。每组开头的单词元算术检查和[单独预热](preview-app/warm.json)均不计入。首词列为四次长答的平均等待时间，含初始化和提示处理。两题总秒为每轮两道题请求耗时之和的平均值。

两种方式在[入口回归](preview-app/checks.txt)后分别运行。所有 24 条正式记录都与贪心对照逐题核对输入、回答和采样 ID，含结束符。与独立程序的 24 对可见回答共 3,712 个词元，每个位置一致。还核对每题候选数、命中数、验证批次和回滚长度。

## 实际的中间更新次数

[界面入口](../../Apps/iOS/LocalChat.swift)接收引擎产生的完整 UTF-8 前缀。逐次版每次都安排一次主线程更新。[合并版](../../Apps/iOS/ReplyPreview.swift)为每次请求单独创建缓冲，首次完整前缀立即提交，之后按约 50 ms 的最小间隔发布最新前缀。正常结束采用引擎的最终文本。停止或报错时取出最后的完整前缀，并关闭仍在排队的刷新。推理引擎仍按每个词元执行停止检查。

| 题组 | 刷新方式 | 轮次 | 可见词元 | 中间更新 | 缺页 | 页面调入 | 输出 token/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 编程 | 逐次 | [1](preview-app/prior-code-1.json) | 512 | 512 | 154,317 | 192 | 59.45 |
| 编程 | 逐次 | [2](preview-app/prior-code-2.json) | 512 | 512 | 153,834 | 1 | 58.82 |
| 编程 | 合并 | [1](preview-app/rows-code-1.json) | 512 | 185 | 152,455 | 18,847 | 49.25 |
| 编程 | 合并 | [2](preview-app/rows-code-2.json) | 512 | 168 | 148,024 | 0 | 58.14 |
| 写作归纳 | 逐次 | [1](preview-app/prior-writing-1.json) | 414 | 414 | 119,817 | 31,830 | 31.59 |
| 写作归纳 | 逐次 | [2](preview-app/prior-writing-2.json) | 414 | 414 | 108,097 | 376 | 39.54 |
| 写作归纳 | 合并 | [1](preview-app/rows-writing-1.json) | 414 | 175 | 104,075 | 0 | 45.71 |
| 写作归纳 | 合并 | [2](preview-app/rows-writing-2.json) | 414 | 174 | 103,976 | 0 | 45.91 |

更新次数统计主线程实际写入对话的中间文本，排除最终赋值。它与 SwiftUI 绘制帧数不同。解码时间在引擎内计量，未测量文字到达屏幕的延迟。合并刷新可能让中间文本更晚上屏。

[进程事件采样](../../Backends/LlamaCpp/Apple/LlamaCppBackend.swift)只对模拟器 Debug 的测试请求启用。首次确认输出时读取 TASK_EVENTS_INFO，完成时再次读取。区间含末尾结束符检查和状态收尾，比可见解码计时略长。缺页可能由已有内存页建立映射而产生。页面调入次数来自进程级 pageins 计数，涵盖所有线程，不能直接归属于某个专家或换算实际闪存字节数。

[预热](preview-app/warm.json)两道编程题分别记录 109,074 和 29,870 次页面调入，对应 19.05 和 34.26 token/s。没有主动清空文件缓存，也未人为制造内存压力。正式测量只有两轮，无法隔离系统调度、模型页驻留和提示差异的影响。关于 [MobiInfer 的专家预取](Lookahead.md)，这些事件有助于判断何时值得预取，不能单凭相关性证明预取会加速解码。

## 复测

按[索引共享的复测说明](Selection.md#复测)准备模型和三个构建目录。先单独验证首个中文字符、突发更新、末尾刷新、中断、单词元回复与清空。第二条命令在同一目录分别输出 DD 和 Preview 下的两个 .app 完整路径，将它们依次记作 `$prior` 和 `$current`。最后一次测试将合并版留在模拟器，常规构建不启用合并开关。

```bash
Scripts/check-preview.sh
QWEN_PREVIEW_AB=1 Scripts/check-fold-app.sh "$team" "$fold" "$sel"
xcrun simctl install "${SIMULATOR_ID:-booted}" "$prior"
SIMCTL_CHILD_QWEN_BENCH_SUITE=code SIMCTL_CHILD_QWEN_BENCH_MTP=1 Scripts/benchmark-simulator.sh qwen4 repack 8 256
QWEN_ROW_DRAFT=24 QWEN_ROW_DEPTH=both Scripts/benchmark-app-rows.sh "$prior" "$current"
```

核对本次存档用以下命令。

```bash
python3 -B Tests/VerifyPreview.py Docs/Measurements/preview-app
```
