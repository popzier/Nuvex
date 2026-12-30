# 开发指南

所有命令默认从仓库根目录运行。当前验证环境是 Apple Silicon Mac 和 Xcode 27.0；代码使用受 `#available` 保护的 iOS 26 SDK API，因此最低部署版本与构建 SDK 版本不同。

## 架构与职责

完整边界和新增平台流程见 [Architecture.md](Architecture.md)。

- `Apps/iOS/`：SwiftUI 页面、会话状态、设备授权和 iOS 渲染。
- `Apps/macOS/`：菜单栏、监听、转发和推理子进程入口。
- `Core/Inference/`：Foundation-only 推理 API、取消、注册与独立 Swift Package 测试。
- `Core/Runtime/` / `Core/AgentRuntime/`：跨平台 JavaScript SDK 与 Agent 源码。
- `Core/Contracts/` / `Core/Resources/`：JSON 契约、模型目录及许可资源。
- `Core/Apple/`：Apple 共用实现，包括模型管理、工作区、网络、Markdown 和 JavaScriptCore 宿主。
- `Backends/LlamaCpp/Apple/`：llama.cpp 的模型生命周期和本机推理。
- `Build/targets.json`：Apple 源码清单。架构测试会分别比对 iOS 和 macOS 工程的源码，Mac 集成测试脚本直接使用 `macos-tests` 清单。

只有应用组合入口选择具体 backend。会话通过 `InferenceBackend` 调用；新增实现和模型格式的接入要求见 [Backends](../Backends/README.md)。

小应用 SDK 的源文件是 `Core/Runtime/native-sdk.js`，修改后运行 `python3 Scripts/generate-native-sdk.py`。Swift 文件 `Core/Apple/NativeSDKSource.swift` 是生成产物。修改 SDK 行为时同步维护 `Apps/iOS/AgentSkills/native-app-sdk/references/api.md` 及章节元数据。游戏项目运行说明维护在 `native-game-sdk/references/project.md`，旧原生小游戏参考保留在 `references/gameplay.md`，两个 `SKILL.md` 只维护使用方式，不复制通用接口定义。`Docs/NativeSDK.md` 是导航索引。

## 常规构建

```sh
bash Scripts/build.sh simulator
bash Scripts/build.sh device
bash Scripts/build.sh macos
```

`device` 默认禁止签名，适用于验证编译。实际签名和安装使用 `Scripts/install.sh`，或在 Xcode 中选择自己的开发团队。iOS 的 `BUILD_CONFIGURATION` 默认 `Debug`，`DERIVED_DATA_PATH` 默认 `.build/DD`。

macOS 可直接打开 [NuvexMac.xcodeproj](../Apps/macOS/NuvexMac.xcodeproj)，选择 `NuvexMac` 和 “My Mac” 运行。命令行使用同一 Scheme，默认以 `Release` 和本地临时签名构建，`DERIVED_DATA_PATH` 默认为 `.build/mac-host/DD`，产物为 `.build/mac-host/Nuvex Mac.app`。首次构建时工程调用 `Scripts/smoke.sh --prepare-only` 下载并校验 llama.cpp 框架，后续复用本地缓存。

仓库保留已有 Bundle ID 和钥匙串命名，以兼容现有安装。它们属于应用身份，不是账户凭证。开发分支可以通过 Xcode 或 `BUNDLE_ID` 覆盖 Bundle ID；脚本测试自定义包名时也应使用相同值。更改 Bundle ID 或钥匙串服务名会影响已有数据和密钥的可见性。

## llama.cpp 与芯片支持

`Vendor/iphoneos/libllama.a` 和 `Vendor/iphonesimulator/libllama.a` 是仓库中的预编译依赖；上游版本为 `b13721`。头文件和许可证一同保留。源码下载由构建脚本校验固定 SHA-256。需要完整 Xcode、CMake、Apple SDK 和可用网络才能重建。

真机预编译库面向支持 I8MM、FP16、DotProd 的设备，已用于 iPhone 16 Pro；不能据此认定所有 iOS 17 设备均可运行本地推理。模拟器库也包含针对 Apple Silicon 的优化。请按目标芯片调整 `Scripts/build-llama.sh` 的架构参数后重建。

```sh
# 为不支持 I8MM 的 Mac 重建模拟器库
SIM_I8MM=0 bash Scripts/build-llama.sh iphonesimulator

# 重建默认两个平台；仔细检查脚本中的目标架构
bash Scripts/build-llama.sh
```

带有 `Scripts/Native/Phone/`、`benchmark-*`、`profile-*` 的脚本主要服务研究实验，不是初次运行的必要步骤。相关历史数据和各项实验条件见 [Inference.md](Inference.md)。

## AgentRuntime

已经生成的 `Core/AgentRuntime/Generated/PiAgent.js` 随应用打包。仅修改 Swift 时无需 npm 安装。修改 JavaScript 后，使用锁文件重建：

```sh
cd Core/AgentRuntime
npm ci
npm run build
```

不要手工编辑生成的 `PiAgent.js`。保留打包器生成的第三方许可注释。此目录标记为私有 npm 包，不用于发布 npm 包。

## 验证层次

推理接口独立测试：`swift test --package-path Core/Inference --scratch-path .build/inference-tests`。共享 SDK 的 Node 测试无需 Apple 宿主；其余 Apple 测试仍需要 macOS。

| 入口 | 依赖与作用 |
| --- | --- |
| `Scripts/check-unit.sh` | macOS、Swift、Python、Node.js 20+；无模型、无设备、无远程推理请求 |
| `Scripts/check-backend-adapter.sh` | 验证 backend 与旧调用兼容、取消和错误路径；需要 macOS 框架，不加载模型 |
| `Scripts/check-sdk-document.sh` | 校验 SDK 章节和按需检索规则 |
| `Scripts/check-native-authoring.sh` | 在 macOS 隔离工作区验证原生页面创作行为 |
| `Scripts/check.sh` | 基础测试和真机/模拟器编译，按本机资源追加内核或推理检查 |
| `Scripts/check-mac-resume.sh` | 无模型、无第三方 API；局域网 TLS 连接中断、结果恢复及显式取消 |
| `Scripts/test-mac-host.sh` | 需要兼容 GGUF 模型；验证配对、流式传输和取消 |
| `Scripts/test-mac-simulator.sh` | 需要已启动模拟器和兼容模型 |

`Scripts/check.sh --network` 允许下载器测试进行联网测试。默认基础测试不使用账户密钥，不进行第三方付费推理。

`Tests/BackgroundConversationUITests.swift` 使用模拟器专用延迟接口，实际按 Home 键并返回，检查回复完成且没有重复消息。`Core/Inference` 的暂停测试检查恢复与暂停期间取消。

## GitHub Actions

- `Checks` 会检查公开文件、截图隐私、单元测试和脚本语法。只改仓库根目录的 Markdown 或 `Docs/` 下的文件时，推送和拉取请求会跳过三项应用编译。应用内的 `SKILL.md` 等资源仍会触发编译。需要单独验证时，在 Actions 中手动运行对应流程。
- 三项应用编译优先使用 macOS 26 Intel，`Checks` 优先使用 macOS 26 arm64。重新运行时切换到另一种架构的构建机。iOS 模拟器编译目标仍为 arm64。
- 如果首次运行因 GitHub 未分配托管构建机而失败，`Retry CI on runner shortage` 会检查任务和错误注释，符合条件时自动重跑一次。编译或测试失败、手动取消、发布流程均不自动重试。排查时可在原运行记录的尝试列表中查看两次结果。

## 发布前

运行 `python3 Scripts/check-public-release.py` 检查许可文件、已纳入版本管理的敏感文件及常见凭证格式。它同时检查已知资料标识和截图附加元数据，但不是完整的秘密扫描工具，也不会修改 Git 历史。清理步骤和无历史导出方式见 [PrivacyReview.md](PrivacyReview.md)。正式发布前还需审阅历史提交、测量日志、截屏和会话样例；日志可能包含设备标识或用户输入。

不要提交 `.build`、模型权重、私有签名材料、钥匙串导出、真实访问令牌或配对二维码。不要直接删除历史实验记录以掩盖检查失败。若发现实际泄露，先处理相关凭证，再决定是否清理历史。

## 游戏项目

离线引擎与模板位于 `Core/GameRuntime/`。依赖锁定在 package-lock.json，运行 `npm ci --prefix Core/GameRuntime --ignore-scripts` 和 `node Core/GameRuntime/build.mjs` 可重新生成随 App 打包的 Three.js 资源，MIT 许可证一同保留。使用 `bash Scripts/check-game-workspace.sh` 验证目录隔离、草稿发布、真实 WebGL、标准模块、玩法自检和 Pi 错误修复。

## 版本发布

[Mac 通用包和 GitHub Release](MacRelease.md) · [本机 TestFlight 构建和上传](TestFlight.md)
