# 本地模型重测小程序功能

2026-12-27。使用 **Qwen2.5-Coder-3B-Instruct Q4_K_M** 重跑现有小程序功能。**原生小程序主流程及 23 项补充运行时检查通过，旧 HTML 工具协议未通过。** 本轮使用模拟器本地 CPU 推理，未使用 Luna、外部 API 或远程回退，未测试真机。

## 环境与来源核验

- iPhone 15 Pro 模拟器，iOS 17.2；宿主为 Apple M2 Pro Mac，32 GB 内存。
- 当前 App 的本地 Engine 与 PiRuntime。CPU、4 线程、温度 0、4096 上下文、1536 回复上限，无 MTP。
- 文件 `qwen2.5-coder-3b-instruct-q4_k_m.gguf`，2,104,932,800 bytes，复制到模拟器后重新校验 SHA-256：`724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7`。
- 测试入口显式扫描并选择 `.local`，启用 `QWEN_LOCAL_AGENT_ONLY=1` 后，推理分发遇到 Luna 或 API 来源直接报错。每次生成记录实际模型文件、后端及 token 用量。原始报告同时确认 `source: local`，[加载日志](local-miniapp-validation/native.console.txt)确认本地 Q4_K - Medium 权重与 CPU 上下文。

原测试启动参数只选择文件，没有选择推理来源。本次补齐该 Debug 入口，避免把远程结果当成本地结果；没有改变正常使用时的来源选择。

## 功能结果

沿用上一轮的提示和现有 SDK，包括样例、页面设计说明及自动图标回退。任务是简单计数器，SDK 中提供了相关示例，因此不等同于独立编写复杂应用或通用编程基准。

| 原生检查 | 结果 |
| --- | --- |
| 本地模型生成 main.js，初始 0、每次增加 2 | 通过，真实代码写入并运行 |
| 运行一次增加事件 | 通过，count 为 2 |
| 手动改标题，再由本地模型改按钮文字 | 通过，标题“新的计数器”、按钮“再加一次”，状态仍为 2 |
| 图标信息保留 | 通过 |
| 复制源码且不复制运行数据 | 通过 |
| 源码回退 | 通过，恢复原代码，状态仍为 2 |
| 重启 App 并重新载入 | 通过，count 恢复为 2 |

[原生流程证据](local-miniapp-validation/native.json)、[重启恢复](local-miniapp-validation/restart.json)、[本地原始生成](local-miniapp-validation/native-calls.json)。没有手工修复模型输出。

使用这次本地生成的源码，再对字节一致的生产 NativeScript、AppSession 代码及当前 CodingWorkspace 执行 Mac JavaScriptCore 检查，**23 项通过**。包括连续 20 次操作累加至 40、重置、输入框/开关/滑块状态保存与恢复、实例隔离，以及错误脚本、非法组件、界面上限、超长写入和事件异常的处理。[详细检查项](local-miniapp-validation/feature-checks.json)。这些补充检查不是模拟器手势测试。

其中计数器使用本次模型输出；表单控件及错误场景使用固定测试夹具，不代表模型生成了所有这些场景。

## 实际速度

| 调用 | 输入 token | 输出 token | 连续生成 token/s | 首 token 秒 | 总耗时秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原生创建 | 1100 | 128 | 30.42 | 21.38 | 25.59 |
| 原生修改 | 1132 | 122 | 27.72 | 21.87 | 26.27 |
| HTML 首轮（失败） | 414 | 46 | 33.62 | 7.49 | 8.86 |
| HTML 修改（失败） | 465 | 46 | 33.36 | 8.36 | 9.73 |

成功的两次原生生成合并为 **29.04 token/s**，按 `sum(output - 1) / sum(decodeSeconds)` 计算。输入处理约 52 token/s，主要等待发生在预填充阶段。输出均自然结束，没有达到回复上限。只有一组流程，未测试长期负载，不能估计稳定性能区间。

以上来自模拟器 CPU，不是此前 Mac Metal 的 60.48 token/s，也不是手机速度。失败的 HTML 输出不计入成功原生生成的合并速度。用户此前的手机 50 token/s 目标在本轮没有得到验证。

## HTML 失败记录

两轮本地模型都返回 JSON 中的 `answer`，内容重复创建需求，没有生成 `write_file` 工具调用，最终没有 index.html，无法执行页面按钮验证。[模型原始输出](local-miniapp-validation/html-calls.json)、[最终检查结果](local-miniapp-validation/html.json)、[对话记录](local-miniapp-validation/html-conversation.json)。

界面备注仍会显示“已保存到当前对话项目 · 0 个 HTML 页面”，与实际写入情况不符，延续了[上一轮发现的问题](MiniAppValidation.md)。本次补齐 Debug 测试，首轮必须实际写出文件，最终结果总会落盘；因此没有继续将最终无页面或首轮失败算作通过。产品的完成提示与模型的 HTML 工具协议问题尚未修复。

## 复测与保留状态

```bash
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
  -derivedDataPath .build/DD -destination 'generic/platform=iOS Simulator' build
python3 -B Scripts/check-local-miniapps.py --model coder3
```

脚本不需要启动或配对 Luna，会检查已下载的本地权重并复制至模拟器。任何来源错误立即终止；模型功能失败保留证据并返回失败状态。当前 HTML 用例未通过，复测整体应视为未全通过。脚本最后打开原生测试计数器，模拟器保留本地模型选项及测试样例，其他已有应用保留。

iOS 模拟器 Debug、iOS Release 构建及 103 项 Python 回归测试通过。测试新增的来源保护和 token 记录均仅在 Debug 测试标记下启用，没有修改推理内核。

[机器可读汇总](local-miniapp-validation/summary.json)。

![本地模型生成的计数器](local-miniapp-validation/final.png)
