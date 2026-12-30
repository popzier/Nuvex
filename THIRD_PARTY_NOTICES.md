# 第三方声明

根目录的 [MIT License](LICENSE) 适用于 Nuvex 自有代码。以下第三方内容保留各自的版权和许可声明。

| 组件 | 用途 | 仓库中的声明 |
| --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp)，`b13721` | 推理引擎、头文件与预编译库 | [Vendor/llama-LICENSE.txt](Vendor/llama-LICENSE.txt) |
| [Pi Agent](https://github.com/badlogic/pi-mono)，`@mariozechner/pi-agent-core` 0.73.1 | Agent 循环与工具调用 | [Core/Resources/Pi-LICENSE.txt](Core/Resources/Pi-LICENSE.txt)、JavaScript 打包文件中的许可注释 |
| [TypeBox](https://github.com/sinclairzx81/typebox)，1.4.12 | Pi 的传递依赖，包含在 Agent 打包文件中 | [Core/Resources/TypeBox-LICENSE.txt](Core/Resources/TypeBox-LICENSE.txt) |
| [Three.js](https://github.com/mrdoob/three.js) 0.180.0 | 离线 3D 游戏运行环境 | [Three.js MIT License](Core/GameRuntime/Bundled/three/LICENSE) |
| [esbuild](https://github.com/evanw/esbuild)，0.25.12 | 开发期 JavaScript 打包 | npm 安装包中的 LICENSE；版本见 [锁文件](Core/AgentRuntime/package-lock.json) |

`Core/AgentRuntime/package-lock.json` 固定直接依赖与传递依赖。`Core/AgentRuntime/Generated/PiAgent.js` 是生成的打包文件，需保留其中的第三方法律注释；不要将根目录许可证替换写入第三方文件。

模型权重不包含在仓库或安装包中。推荐模型的原始作者、量化来源、版本、修改说明和适用许可见[模型许可声明](MODEL_LICENSES.md)。[Apache 2.0 正文](Core/Resources/Apache-2.0.txt)随 iOS 和 macOS 应用提供。其他来源的权重请单独核对授权。

`Docs/Measurements/` 保存历史研究数据。预编译库、第三方源码片段与补丁的重新分发仍需保留适用的上游声明。
