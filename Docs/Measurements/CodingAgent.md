# pi HTML Agent 模拟器验证

2026-12-27，在已启动的 iPhone 15 Pro / iOS 17.2 ARM64 模拟器中完成。模型是本工程已有的 Qwen4-35B-A3B IQ1_S + Q1 PLE，本地 llama.cpp 推理，未使用远端模型。pi-agent-core 0.73.1 通过 JavaScriptCore 运行。模拟器性能来自 Mac，本文不报告真机性能。

真实模型连续完成两轮：

1. 创建带按钮的 `index.html`，按钮点击后在页面显示“你好”。pi 执行 `write_file`，成功写入。
2. 同一对话要求把按钮文字改成“再点我”，保留原有功能。pi 执行 `read_file`、`edit_file`，均成功。

随后切换新对话再打开历史项目，使用 WKWebView 加载保存的文件；程序化点击按钮，检查 DOM 中同时包含“再点我”和“你好”。结果通过。重新安装最新模拟器构建并重启 App，通过保存的对话 ID 恢复项目，再次运行同样的 WebKit 检查，结果通过。最后模拟器停留在项目预览页。

- [两轮聊天记录](coding-agent/conversation.json)
- [pi 原始消息与工具结果](coding-agent/agent.json)
- [生成的 HTML](coding-agent/index.html)
- [预览交互检查](coding-agent/preview.json)
- [重启后的检查](coding-agent/reopen.json)
- [预览截屏](coding-agent/preview.png)

额外的 macOS JavaScriptCore 回归覆盖真实 pi 工具循环、原生文件修改、工具结果消息、不同会话目录隔离、路径穿越、符号链接及不匹配编辑，均通过。Debug 模拟器构建通过。

复测入口：`Scripts/check-coding.sh`。需要已有启动的 ARM64 模拟器和 App 内 Qwen4 权重。复测会新建测试对话及项目，保留已有历史。首版 HTML 为单文件内联 CSS / JS，最大 24 KB；完整模型上下文为 4,096 token，长对话可能需要缩短页面或另开对话。
