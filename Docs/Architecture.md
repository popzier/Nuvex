# 架构与平台边界

```text
Apps/
  iOS/                     SwiftUI、会话、权限、设备能力、渲染及组合入口
    Nuvex.xcodeproj        iOS Xcode 构建入口
  macOS/                   菜单栏、LAN 服务、云转发和推理进程
    NuvexMac.xcodeproj     macOS Xcode 构建入口
  Windows/                 接入说明；尚未实现
  Android/                 接入说明；尚未实现
Core/
  Inference/               独立 Swift Package：请求、结果、取消与 backend 协议
  Runtime/native-sdk.js    不依赖 Apple 的小应用 SDK
  AgentRuntime/            Pi Agent 与生成的嵌入包
  Contracts/               跨语言 JSON 契约
  Resources/               模型目录、运行时许可证
  Apple/                   Apple 共享实现，不伪装为跨平台实现
Backends/
  LlamaCpp/Apple/           当前本机推理实现及旧 UI/测速兼容适配
Build/targets.json         Apple 源文件清单
```

## 依赖方向

```mermaid
flowchart LR
  IOS[Apps/iOS] --> API[Core/Inference]
  Mac[Apps/macOS] --> API
  IOS --> Apple[Core/Apple]
  Mac --> Apple
  IOS --> Llama[Backends/LlamaCpp/Apple]
  Mac --> Llama
  Llama --> API
  Llama --> Vendor[Vendor/llama]
  IOS --> JS[Core/Runtime + AgentRuntime]
  Future[Windows / Android adapters] -. future .-> Contracts[Core/Contracts]
  Future -. future .-> JS
```

应用组合入口可以引用具体 backend，但 `LocalChat` 通过注入的 `InferenceBackend` 工作。接口包不能依赖 SwiftUI、UIKit、AppKit、Security、Metal 或 llama；Apple 公共层不能导入应用界面。架构测试会检查这些导入边界、两个工程的共享 Scheme 和源码清单。

iOS 与 macOS 各有独立的 Xcode 工程和共享 Scheme。Mac 的命令行入口 `Scripts/build-mac-host.sh` 也使用 `NuvexMac` Scheme。源码文件按平台存放，两端共享代码显式来自 `Core` 和 `Backends`。当前 Apple 目标按源码清单编译同一份推理 API；接口包另外支持独立构建与测试。

## 推理 backend

接口只描述模型引用、通用生成参数、历史、取消、流式前缀、结果和资源释放。线程数、Metal、缓存、量化与 MTP 选项属于 llama backend，放在以 backend ID 命名的配置空间。诊断数据是可选项，其他实现无需理解 llama 的测速字段。

默认实现为 `LlamaCppBackend`。旧研究脚本仍可通过 `Engine` 类型别名运行；兼容转换与 benchmark 诊断留在该 backend 目录，不进入接口包。请求不会因 backend 未注册或失败而自动换用其他实现。

新增实现见 [backend 贡献说明](../Backends/README.md)。当前没有运行时二进制插件加载，也没有新增替代推理库。模型库界面目前仍围绕 GGUF；贡献不同格式时还需接入模型导入和选择。

## JavaScript 与设备能力

`Core/Runtime/native-sdk.js` 只生成渲染节点、状态和宿主请求。其 Apple 宿主是 `Core/Apple/NativeScript.swift`；iOS 会话、SwiftUI 渲染和设备授权位于 `Apps/iOS`。共享 SDK 已加入不依赖 Apple 的 Node 测试，生成的 Swift 嵌入文件经过一致性校验。

Pi Agent 的 JS 包独立位于 `Core/AgentRuntime`，通过平台提供的 `nativeRequest` 与响应桥接调用推理和工作区工具。Keychain、JavaScriptCore、照片、定位、通知、文件容器和系统权限都需要平台适配，不能由跨平台脚本直接绕过。

## Windows 与 Android

两个目录目前仅定义接入边界，不包含可运行客户端，也没有预选 UI 框架。接入顺序建议为：

1. 按 `Core/Contracts` 实现数据读写和桥接，明确日期、路径和图标映射。
2. 选择隔离 JavaScript 宿主并复用共享 SDK/Agent，接入原生渲染器与应用私有存储。
3. 实现系统凭证存储、网络授权和设备权限，不复用 Apple Framework 代码。
4. 在 `Backends/<名称>/<平台>` 实现所需推理适配，加入相同的取消、流式、卸载测试。
5. 添加该平台的实际构建工程和 CI；不要提交空项目冒充平台支持。

本次目录迁移不改变已有应用 Bundle ID、存储路径、LAN 协议或配对数据。`Docs/Measurements` 中保留的原始源码快照、日志路径和哈希属于当时实验，不应解释为当前目录结构。
