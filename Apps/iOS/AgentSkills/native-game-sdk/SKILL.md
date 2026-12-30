---
name: native-game-sdk
description: 在 Nuvex 创建或修改完整浏览器 JavaScript 游戏项目，使用 Three.js、ES 模块、HTML、CSS、Canvas 和 WebGL 实现 2D 或 3D 玩法。
---

# 游戏项目创作

新游戏使用 web-game 工作区，入口为 index.html。按用户想法组织完整项目，使用标准浏览器 JavaScript 和 Three.js 自由实现玩法、场景、动画和界面。允许多文件、资源目录与浏览器可用的库，无需把游戏映射到宿主的原生组件 DSL。

[references/project.md](references/project.md) 介绍运行环境、引擎导入、项目工具和调试。游戏画面在 WKWebView 中运行，宿主导航、代码编辑与模型设置保留 SwiftUI。引擎版本与加载方式由宿主提供。

先查看已有项目，需要时读取相关文件；普通新项目只有空的引擎工作区，“试试 3D 游戏”才使用演示玩法。用户的原始需求和后续明确修正优先于模板内容；收到“继续”时，继续先前未完成的用户目标，不能把现有演示当成需求。通过工具实际保存，运行 run_game，并在 script 中针对用户要求的实际玩法和规则编写自检，返回 {passed:true,...检查证据}。结合加载、脚本、渲染及玩法自检错误迭代。仅有画面不代表玩法正确，完成时只说明实际实现并检查过的功能。已有游戏的存档和无关功能按本次用户需求保留。

手机运行浏览器 ES 模块。依赖可使用内置 Three.js/addons，其他浏览器库可以放进项目中相对导入。Node.js 和 npm 的构建脚本需在桌面构建为浏览器资源。当前游戏运行器支持本地资源，远程网络尚未接入权限桥接。不要把未知外部资源作为必需依赖。

如果项目清单未标记为 web-game，且仍以 main.js 的 render() 返回原生组件，则是旧版原生小游戏。继续使用宿主提供的原生 SDK 章节，并参考 [references/gameplay.md](references/gameplay.md)，不会自动迁移其运行数据。
