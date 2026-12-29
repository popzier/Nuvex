# pi HTML Agent：iPhone 真机验证

2026-12-27，将当前开发签名 Debug 版本安装到连接的 iPhone 16 Pro，系统 iOS 26.7.1。保留手机已有的权重与历史，安装前将 Application Support 备份到本机 `.build/coding-phone/previous-support`；安装后核对旧对话 ID 全部保留。

使用手机原有的 Qwen4-35B-A3B IQ1_S + Q1 PLE，推理在 iPhone 上完成。CPU 权重重排、4 线程、温度 0、MTP 关闭；编程请求使用 4,096 上下文、每次最多 1,536 输出。Mac 负责构建、安装、启动测试和取回结果，没有提供模型推理。测试未切换飞行模式。

## 流程结果

| 验证项 | 结果与证据 |
| --- | --- |
| HTML 生成 | pi 调用 `write_file`，保存包含按钮与内联 JavaScript 的 `index.html`，146 字节 |
| 对话内修改 | 同一项目继续对话，pi 成功调用 `read_file`、`edit_file`；按钮由“点我”变成“再点我”，文件变为 149 字节 |
| 修改准确性 | 前后文件对比确认仅按钮文字变化，点击处理代码和文档其他部分不变 |
| 预览交互 | 真机 WKWebView 加载文件，程序化点击 DOM 按钮后，页面文字包含“再点我”和“你好” |
| 历史与重启恢复 | 完整结束两轮对话后重启 App，通过保存的对话 ID 恢复同一项目，WebKit 交互检查再次通过 |
| 可见界面 | 修正自动恢复测试入口的弹窗时机后，真机截屏确认显示 HTML 项目、预览/源码切换和“再点我”按钮 |

按钮点击由测试代码通过 WebKit 执行并读取 DOM 断言，不是人工触屏记录。可见预览页另以真机截屏确认。这次仅验证一个很小的 HTML 页面，不能据此推断复杂项目表现。

## 耗时

| 对话轮次 | 完整耗时 |
| --- | ---: |
| 第一轮：创建页面并返回说明 | 250.567 秒，约 4 分 11 秒 |
| 第二轮：读取、修改并返回说明 | 789.477 秒，约 13 分 9 秒 |
| 两轮合计 | 1,040.044 秒，约 17 分 20 秒 |

耗时来自 pi 消息中本轮 user 至最终 assistant 的时间差，包含模型输入处理、输出和工具执行，不含首次启动及后续预览/重启检查。首轮在约 99.5 秒时已经写入文件，剩余时间主要用于工具结果回填后的模型调用。截屏显示多次较长上下文预填充；这套模型在手机上的交互速度仍需优化。没有把整任务耗时转换成 token/s。

## 自动恢复入口修正

首次自动冷启动恢复时，DOM 检查通过，但随后截屏显示黑屏。修正 `ChatView` 的 DEBUG 自动恢复入口：等待 UIApplication 进入 active，再留出首帧显示时间后弹出项目预览。重新构建、签名安装，并重复冷启动恢复，确认可见页面正常。

该修正只影响 DEBUG 自动恢复测试入口的弹窗时机，模型、pi 工具循环和文件工具未改动。完整两轮模型任务取自修正前的实测；修正后复测了恢复、WebKit 交互及可见预览。最终手机保留修复后的开发签名版本，停留在已保存项目的预览页。

原始记录：

- [两轮对话](coding-agent-phone/conversation.json)、[pi 消息和工具执行结果](coding-agent-phone/agent.json)
- [生成的原始 HTML](coding-agent-phone/initial.html)、[修改后的 HTML](coding-agent-phone/index.html)
- [首次预览交互](coding-agent-phone/preview.json)、[重启后交互](coding-agent-phone/reopen.json)
- [任务耗时](coding-agent-phone/timing.json)、[设备与配置](coding-agent-phone/configuration.json)
- [正常流程预览截屏](coding-agent-phone/preview.png)、[修复后重启预览截屏](coding-agent-phone/reopened-preview.png)
