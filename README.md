<p align="center">
  <strong>简体中文</strong> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <img src="Apps/iOS/Assets.xcassets/AppIcon.appiconset/AppIcon.png" width="104" height="104" alt="Nuvex">
</p>

<h1 align="center">Nuvex</h1>

<p align="center">
  <strong>在 iPhone 上离线运行大模型，也能用 Mac 的算力继续对话。</strong><br>
  下载或导入 GGUF 模型即可本机对话。扫码配对 Mac 后，在同一段对话里切换到 Mac 上的模型。
</p>

<p align="center">
  <a href="https://github.com/popzier/Nuvex/actions/workflows/checks.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/checks.yml/badge.svg?branch=main" alt="基础检查与单元测试"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/ios-simulator.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/ios-simulator.yml/badge.svg?branch=main" alt="iOS 模拟器 Debug 构建"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/ios-device.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/ios-device.yml/badge.svg?branch=main" alt="iOS 真机 Release 无签名构建"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/macos.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/macos.yml/badge.svg?branch=main" alt="macOS Release 构建"></a>
</p>

<p align="center">
  <a href="#nuvex-mac">Nuvex Mac</a> ·
  <a href="Docs/Usage.md">使用指南</a> ·
  <a href="Docs/Development.md">开发指南</a> ·
  <a href="Docs/NativeSDK.md">原生 SDK</a> ·
  <a href="Docs/Architecture.md">项目架构</a> ·
  <a href="CONTRIBUTING.md">参与贡献</a>
</p>

<p align="center">
  <img src="Docs/Showcase/Nuvex-zh.gif" width="720" alt="在 iPhone 本地运行 Qwen3.5-0.8B，再切换到 Mac 上的 Qwen3.5-2B 继续对话。">
</p>

<p align="center">
  <a href="Docs/Showcase/Nuvex-zh.mp4">查看高清 MP4 · 19 秒</a><br>
  <sub>iOS 26 模拟器和推理服务运行在同一台 Mac 上。演示使用替代中文字体，画面经过剪辑，速度不代表真机表现。</sub>
</p>

<details>
<summary>查看四张高清截图</summary>

<p align="center">
  <a href="Docs/Showcase/gguf.png"><img src="Docs/Showcase/gguf.png" width="23%" alt="本地模型"></a>
  <a href="Docs/Showcase/phone.png"><img src="Docs/Showcase/phone.png" width="23%" alt="本机对话"></a>
  <a href="Docs/Showcase/picker.png"><img src="Docs/Showcase/picker.png" width="23%" alt="切换模型"></a>
  <a href="Docs/Showcase/mac.png"><img src="Docs/Showcase/mac.png" width="23%" alt="Mac 回复"></a>
</p>

</details>

## 下载与测试

| 平台 | 版本 | 如何体验 |
| --- | --- | --- |
| iPhone · iOS 17+ | Nuvex - Local AI Studio v1.1 | [TestFlight 公开邀请](https://testflight.apple.com/join/nWdj3PVZ) · 构建版本需经 Apple 处理和外测审核，可安装版本及名额以 TestFlight 实际显示为准。 |
| Mac · macOS 15+ | Nuvex Mac v1.1 | 从 [GitHub Releases](https://github.com/popzier/Nuvex/releases/tag/v1.1) 下载 Universal ZIP，解压后将 `Nuvex Mac.app` 移到“应用程序”。启动后在菜单栏中打开。 |

Mac 版使用本地临时签名，未经 Apple 公证，macOS 可能阻止首次打开。请先核对发布页的 SHA-256 校验值，或按下方说明[从源码构建](#从源码构建-nuvex-mac)。安装包不含模型权重。

请在 [Issues](https://github.com/popzier/Nuvex/issues) 反馈设备型号、系统版本、构建号和复现步骤。分享截图或日志前，请移除 API Key、配对码和私人对话。

## 两种本地推理方式

| | iPhone 本机 | 通过 Mac |
| --- | --- | --- |
| 模型放在哪里 | iPhone | Mac |
| 需要什么连接 | 模型下载好后可离线对话 | 两台设备在同一局域网，Mac 保持唤醒 |
| 如何开始 | 在「设置 → 本地模型」下载或导入支持的 GGUF 文件 | 在 [Nuvex Mac](#nuvex-mac) 开启局域网共享，用 iPhone 扫码配对 |

试试让 iPhone 上的模型根据一段描述想三个照片标题，再点输入框下方的模型名称，切换到 Mac 上的模型，追问「把第二个标题翻译成英文」。两种本地模式都不需要云端 API Key，Mac 断线时也不会自动切换到云端。

## Nuvex Mac

Nuvex Mac 是一款常驻 macOS 菜单栏的应用。想用手机装不下的模型时，可以把 GGUF 文件留在 Mac 上，用 Mac 的内存和算力运行模型。你仍在 iPhone 上提问，回复会逐步显示在原来的对话里。

<p align="center">
  <a href="Docs/Showcase/mac-models.png"><img src="Docs/Showcase/mac-models.png" width="400" alt="Nuvex Mac 的本地模型面板，已选中两个模型，推理引擎为 Metal"></a><br>
  <sub>「本地模型」示例 · 在开启共享前，先勾选允许 iPhone 使用的模型。</sub>
</p>

1. **选择模型**　点 Mac 菜单栏的 Nuvex 图标，在「本地模型」里选择 GGUF 目录。勾选要共享的模型。推理引擎默认使用 Metal，也可以切换到 CPU。
2. **配对手机**　让两台设备接入同一局域网。在 Mac 的「设备连接」页开启「局域网共享」，在 iPhone 的「设置 → Mac 推理」里点「扫码连接 Mac」，扫描二维码。配对码只能使用一次，5 分钟后过期。
3. **继续对话**　保持 Mac 唤醒，在 iPhone 上选择共享模型。每次提问会把当前问题和最近最多四轮对话发给 Mac。你可以在菜单栏停止生成、卸载模型或解除配对。

局域网共享默认关闭。关闭共享会保留配对，下一次打开共享即可重新连接。详见[支持的模型和配对步骤](Docs/Usage.md#nuvex-mac-菜单栏推理)。

**云端转发可选，默认关闭。** 如果在 Mac 上开启转发并在 iPhone 上选用 Codex 或 DeepSeek，请求会发往相应服务商，并使用 Mac 端账号的额度。

## 更多功能

- **对话** 支持流式回复、停止生成、Markdown 和代码复制。图片文字可在本机识别，直接向模型发送图片需要支持视觉的 HTTPS 接口。
- **模型管理** 在 iPhone 上下载或导入本地模型，调整推理参数。
- **可选接口** 可在 iPhone 上直接连接 OpenAI API 和兼容的 HTTPS 接口。
- **应用与游戏创作** 通过 Pi Agent 创建小应用，编辑代码、恢复版本或预览 [JavaScript 游戏](Core/GameRuntime/README.md)。[原生 SDK](Docs/NativeSDK.md) 提供表单、图表、存储、导航和设备权限管理。示例包括[饮水记录](Docs/Examples/DrinkLog.js)和[散步记录](Docs/Examples/WalkLog.js)。

项目处于持续开发阶段。仓库不包含模型权重、API Key 或个人签名配置。

## 开始开发

需要 macOS、Apple Silicon Mac、完整 Xcode、Python 3 和命令行工具。本项目使用 iOS 26 SDK 的条件可用 API；已在 Xcode 27.0 验证，iPhone 最低部署版本为 iOS 17，Mac 伴随应用最低为 macOS 15。完整测试及共享 JavaScript 构建需要 Node.js 20 或更高版本和 npm。

```sh
open Apps/iOS/Nuvex.xcodeproj
```

选择 `Nuvex` Scheme 和 ARM64 iPhone 模拟器运行。仓库包含两个平台的 llama 静态库，常规构建不需要下载模型或重新编译 llama.cpp。

也可从命令行构建模拟器版本：

```sh
bash Scripts/build.sh simulator
```

本地推理库对芯片指令集有要求；在不同芯片上运行前，请阅读[开发指南](Docs/Development.md)中的依赖与架构说明。打开已保存的小应用不需要加载模型。

## 安装到 iPhone

在 Xcode 的 Signing & Capabilities 中选择自己的开发团队，并按需要设置唯一 Bundle ID。也可以使用安装脚本：

```sh
DEVELOPMENT_TEAM=YOUR_TEAM_ID \
BUNDLE_ID=com.example.Nuvex \
bash Scripts/install.sh "YOUR_IPHONE_NAME"
```

脚本使用你本机的开发签名安装；设备需已配对并可访问。TestFlight 发布请参阅[独立配置说明](Docs/TestFlight.md)。更改 Bundle ID 后会安装为独立应用。

## 从源码构建 Nuvex Mac

用 Xcode 打开 [NuvexMac.xcodeproj](Apps/macOS/NuvexMac.xcodeproj)，选择 `NuvexMac` Scheme 和 “My Mac”，按 ⌘R 启动。应用图标会出现在菜单栏。也可从仓库根目录运行以下命令。

```sh
bash Scripts/build-mac-host.sh
open ".build/mac-host/Nuvex Mac.app" --args --models "$PWD/Models"
```

首次构建可能下载经过哈希校验的 llama.cpp 框架。配对、模型配置和转发选项见[使用指南](Docs/Usage.md)。

## 检查与测试

顶部徽章显示 `main` 分支的 [GitHub Actions](https://github.com/popzier/Nuvex/actions) 结果。iOS 模拟器编译 Debug 版本，iOS 真机编译未签名的 Release 版本，macOS 编译 Release 版本并校验本地签名。真机运行和配对测试需另行执行。

```sh
# 无需模型、设备或第三方 API Key 的基础测试
bash Scripts/check-unit.sh

# 当前文件的发布前基础检查
python3 Scripts/check-public-release.py

# 基础测试、可选的原生内核检查和 iOS 真机、模拟器构建
bash Scripts/check.sh

# macOS 构建与签名校验
bash Scripts/build.sh macos
```

设备集成测试和推理实验需要额外的模拟器、模型或设备；详见[开发指南](Docs/Development.md)。

## 仓库导航

| 路径 | 内容 |
| --- | --- |
| `Apps/iOS/` | iPhone 应用、对话、创作页面和原生运行时 |
| `Core/Inference/` | 独立 Swift 推理接口、取消、结果与 backend 注册 |
| `Core/Apple/` | Apple 共享的数据、工作区、JavaScriptCore 和网络实现 |
| `Core/Runtime/` | 不依赖 Apple 的小应用 JavaScript SDK |
| `Core/Contracts/` | 跨语言的数据与桥接契约 |
| `Backends/` | 推理实现，目前提供 llama.cpp Apple 适配 |
| `Apps/macOS/` | Mac 菜单栏应用、本地推理及云端转发 |
| `Apps/Windows/`、`Apps/Android/` | 后续平台的接入说明，目前尚无客户端实现 |
| `Build/targets.json` | Apple 应用与测试的源文件清单 |
| `Core/AgentRuntime/` | Pi Agent 源码和 JavaScript 打包配置 |
| `Scripts/` | 构建、安装、检查和基准测试入口 |
| `Tests/` | 无设备测试、集成测试及研究验证程序 |
| `Vendor/` | llama.cpp 头文件、静态库和上游许可 |
| `Docs/` | 使用指南、SDK、开发说明和研究记录 |

代码依赖边界见[架构说明](Docs/Architecture.md)，添加推理实现见[backend 贡献说明](Backends/README.md)。

端侧推理的详细构建参数和历史性能资料保留在[推理与基准测试](Docs/Inference.md)及[测量记录](Docs/Measurements/README.md)中。

## 参与贡献

提交前请阅读[贡献指南](CONTRIBUTING.md)。公开分发前的资料清理与无历史导出方式见[隐私清理说明](Docs/PrivacyReview.md)。缺陷报告和功能建议可通过仓库 Issues 提交；敏感问题的处理方式见[安全说明](SECURITY.md)。

## 许可证

Nuvex 自有代码使用 [MIT License](LICENSE)。依赖许可见[第三方声明](THIRD_PARTY_NOTICES.md)。推荐模型的许可、量化来源和文件校验值见[模型许可声明](MODEL_LICENSES.md)。
