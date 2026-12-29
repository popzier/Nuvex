# 现有小程序功能验证

后续已用 Qwen2.5-Coder-3B 进行了[本地模型重测](LocalMiniAppValidation.md)。本页记录上一轮 Luna 流程。

2026-12-27。测试当前项目的小程序创作与运行功能。原生流程通过，旧 HTML 流程部分通过，发现一次首轮未落盘但提示“已保存”的问题。此次未修改产品源码，未安装到真机。

## 环境与执行

- iPhone 15 Pro 模拟器，iOS 17.2，当前 Debug 构建，保留已有应用数据。
- 使用已有 `Scripts/check-native-app.sh`，真实调用当前 Mac Luna 转发，完成两轮原生代码创作及恢复检查。
- 使用已有 `Scripts/check-coding.sh`，完成 Pi 工具流程检查和旧 HTML 两轮创作、WKWebView DOM 按钮事件验证。
- 补充 23 项检查在 Mac JavaScriptCore 执行，使用 `NativeRuntime.swift` 中未经改写的 NativeScript、AppSession 源码及当前 CodingWorkspace。未把 Mac 检查描述为模拟器手势测试。
- 截图核对原生独立运行界面、计数 2、底部“增加 / 重置”操作栏。没有覆盖真机、iOS 26 Liquid Glass 外观及完整的手势导航。

## 原生小程序结果

| 检查 | 结果 |
| --- | --- |
| AI 创建“随手计数”，每次增加 2 | 通过，main.js 已写入并运行 |
| 执行增加事件 | 通过，count 从 0 变为 2 |
| 手动修改标题、AI 修改按钮文字 | 通过，计数仍为 2 |
| 自动图标生成、编辑后图标信息保留 | 通过 |
| 复制源码时隔离运行数据 | 通过，副本没有继承原存储 |
| 源码版本回退 | 通过，回到原代码，计数仍为 2 |
| App 进程重启、重新加载运行 | 通过，计数恢复为 2 |

原始结果见 [生成与编辑](miniapp-validation/native-smoke.json)、[重启恢复](miniapp-validation/native-restart.json)及[执行日志](miniapp-validation/smoke.log)。测试创建了一个新的计数器，未覆盖已有应用。模拟器最后停留在这个计数器的独立运行页。

## 补充运行时检查

[23 项检查全部通过](miniapp-validation/feature-checks.json)：连续 20 次调用事件累加至 40、重置归零并保存、新会话恢复计数、TextField/Toggle/Slider 事件与状态恢复、实例存储隔离，以及语法错误、缺少 render、无效组件、缺少事件、ActionBar 结构错误、节点/嵌套超限、源码超长、事件抛错等拒绝与错误返回行为。被拒绝的写入和失败事件没有覆盖原源码或保存错误状态。

补充检查使用临时项目，执行后移除，仅保留报告。源码截取文件 SHA-256 为 `60b170d98e2576374226110c1e7715a84a8188f6e0bf2f05b856a43f75238997`。测试工具与编译产物保留在 `.build/miniapp-validation/`。没有执行无限循环脚本，未验证虚拟机强制终止能力。

## 旧 HTML 问题

本轮首个请求是创建 index.html。模型回复“当前没有可用的文件写入工具，无法保存 index.html”，界面备注却为“已保存到当前对话项目 · 0 个 HTML 页面”。第二个请求才成功写入 index.html；最终按钮文字为“再点我”，点击后 DOM 出现“你好”。[两轮原始对话证据](miniapp-validation/html-creation-evidence.json)、[最终 DOM 结果](miniapp-validation/html-dom.json)。

因此把旧 HTML 流程记为**部分通过**。现有脚本只验证第二轮结束后的页面，会返回通过，但不能证明第一轮创建成功。从当前代码可见，HTML 的完成分支未核验是否实际写出了文件，而 LocalChat 仍拼接“已保存”备注。

建议补齐首轮文件存在与按钮文字断言，并让未实际写入的创作显示“未完成”，避免把失败表述为已保存。本轮只记录问题，没有修改该产品行为。

## 截图与汇总

![原生计数器运行页](miniapp-validation/final.png)

[机器可读汇总](miniapp-validation/summary.json)。本次功能验证没有使用本地 Qwen 模型测速结果替代小程序验证。
