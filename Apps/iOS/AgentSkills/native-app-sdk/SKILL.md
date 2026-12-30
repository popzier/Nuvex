---
name: native-app-sdk
description: 在 Nuvex 中创建或修改原生小应用时使用，介绍 JavaScriptCore 与 SwiftUI 的组件、状态、导航、联网、模型及设备服务 API。
---

# 原生应用创作 API

为当前用户需求生成或修改 main.js。运行时是 JavaScriptCore，页面由 SwiftUI 展示。按现有源码保留 State 键及无关功能。

接口的唯一说明源是 [references/api.md](references/api.md)。使用 read_sdk 按章节读取接口签名、参数、约束和示例，已经加载的章节无需再次请求。基础章节 core 和 design 由宿主提供。需要其他功能时，从当前章节索引选择所需 ID，依赖章节会自动载入。

需要游戏回合、计分、胜负或游戏循环时，可以通过 read_skill 加载 native-game-sdk；该技能会复用这里的接口定义。

界面设计结合宿主提供的 Apple Liquid Glass skill。提供可用的空状态、错误处理和用户触发的主操作。网络鉴权使用用户指定的配置名称。

保存前会执行隔离的脚本与交互校验。出现错误时，修复实际失败操作；不要重复提交同一失败代码。完整代码通过检查后由宿主保存。
