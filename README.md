<p align="center">
  <strong>简体中文</strong> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <img src="Apps/iOS/Assets.xcassets/AppIcon.appiconset/AppIcon.png" width="104" height="104" alt="Nuvex">
</p>

<h1 align="center">Nuvex</h1>

<p align="center">
  <strong>在 iPhone 上用一句话描述你的想法，让 AI 生成能直接运行的原生小应用。</strong><br>
  模型可以运行在 iPhone 或局域网内的 Mac 上，也可以接入兼容的 HTTPS 服务。
</p>

<p align="center">
  <a href="https://github.com/popzier/Nuvex/actions/workflows/checks.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/checks.yml/badge.svg?branch=main" alt="基础检查与单元测试"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/ios-simulator.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/ios-simulator.yml/badge.svg?branch=main" alt="iOS 模拟器 Debug 构建"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/ios-device.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/ios-device.yml/badge.svg?branch=main" alt="iOS 真机 Release 无签名构建"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/macos.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/macos.yml/badge.svg?branch=main" alt="macOS Release 构建"></a>
</p>

<p align="center">
  <a href="Docs/Usage.md">使用指南</a> ·
  <a href="Docs/Development.md">开发指南</a> ·
  <a href="Docs/NativeSDK.md">原生 SDK</a> ·
  <a href="Docs/Architecture.md">项目架构</a> ·
  <a href="CONTRIBUTING.md">参与贡献</a>
</p>

## 下载与测试

| 平台 | 版本 | 如何体验 |
| --- | --- | --- |
| iPhone · iOS 17+ | Nuvex - Local AI Studio v1.1 | [TestFlight 公开邀请](https://testflight.apple.com/join/nWdj3PVZ) · 构建版本需经 Apple 处理和外测审核，可安装版本及名额以 TestFlight 实际显示为准。 |
| Mac · macOS 15+ | Nuvex Mac v1.1 | 从 [GitHub Releases](https://github.com/popzier/Nuvex/releases/tag/v1.1) 下载 Universal ZIP，解压后将 `Nuvex Mac.app` 移到“应用程序”。启动后在菜单栏中打开。 |

Mac 版使用本地临时签名，未经 Apple 公证，macOS 可能阻止首次打开。请先核对发布页的 SHA-256 校验值，或按下方说明[从源码构建](#mac-伴随应用)。安装包不含模型权重。

**建议测试**：切换模型后继续对话，创建并重新打开小应用，或按[配对指南](Docs/Usage.md#nuvex-mac-菜单栏推理)连接同一局域网内的 Mac，观察流式回复和停止生成是否正常。

请在 [Issues](https://github.com/popzier/Nuvex/issues) 反馈设备型号、系统版本、构建号和复现步骤。分享截图或日志前，请移除 API Key、配对码和私人对话。

## 用一句话创建小应用

在应用库点「＋」，选择模型，试试输入下面这段话。

> 做一个饮水记录，每次点按钮就记下 250 毫升，显示今天喝了多少水，还能撤销上一次记录。

生成后可以直接预览，继续对话修改界面，或打开编辑器查看代码。保存后从应用库再次打开，无需重新加载模型。也可以先看看[饮水记录](Docs/Examples/DrinkLog.js)和[散步记录](Docs/Examples/WalkLog.js)的示例代码。

## 功能

- **对话**：支持图片提问、本机文字识别、Markdown 回复和代码块复制。直接发送图片需要支持视觉的 HTTPS 接口。
- **应用创作**：通过 Pi Agent 生成原生页面，支持代码编辑、版本恢复和独立应用数据。
- **游戏创作**：支持多文件 JavaScript 项目、资源导入和离线 Three.js 3D 预览。详见[游戏运行环境](Core/GameRuntime/README.md)。
- **原生 SDK**：表单、图表、存储、多页面导航，以及按权限开放的网络和设备能力。
- **多种推理来源**：手机本地 GGUF、已配对的 Nuvex Mac、OpenAI API 或兼容 HTTPS 接口。
- **Mac 伴随应用**：菜单栏管理本地模型，也可主动启用云端转发。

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

## Mac 伴随应用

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

Nuvex 自有代码使用 [MIT License](LICENSE)。第三方代码、打包依赖及模型权重的说明见[第三方声明](THIRD_PARTY_NOTICES.md)。
