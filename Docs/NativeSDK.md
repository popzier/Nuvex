# 原生小程序 API 技能

API 说明已迁移为 Pi 可读取的技能。以下文件同时供开发者阅读和 Pi 创作使用，不再维护另一份接口正文。

- [应用创作技能](../Apps/iOS/AgentSkills/native-app-sdk/SKILL.md)覆盖原生小应用的组件、状态、导航、联网和设备服务。
- [游戏创作技能](../Apps/iOS/AgentSkills/native-game-sdk/SKILL.md)覆盖标准浏览器 JavaScript 多文件游戏项目、Three.js 3D 场景、交互、资源和调试。
- [通用 API 参考](../Apps/iOS/AgentSkills/native-app-sdk/references/api.md)是所有接口签名与约束的唯一说明源。
- [游戏项目工作区说明](../Apps/iOS/AgentSkills/native-game-sdk/references/project.md)介绍离线引擎、项目工具、运行和自检。
- [旧版原生小游戏示例](../Apps/iOS/AgentSkills/native-game-sdk/references/gameplay.md)用于维护已有 main.js 原生小游戏。

Pi 根据需求和现有源码选择技能，通过 read_skill 切换或补读技能，通过 read_sdk 按需载入章节。只有选中的正文会加入生成请求，章节按 ID 去重。技能的 SKILL.md、references 与现有 Liquid Glass skill 一起打包到 App。

[饮水记录示例](Examples/DrinkLog.js) · [散步记录示例](Examples/WalkLog.js)
