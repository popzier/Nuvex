# Core

| Directory | Responsibility | Portability |
| --- | --- | --- |
| `Inference/` | Public Swift backend API, request/result types, cancellation and registry | Foundation-only; independently tested as a Swift package |
| `Runtime/` | Canonical JavaScript app SDK: state, render-node data, events, navigation and host requests | No Apple framework; exercised in Node without an Apple host |
| `AgentRuntime/` | Pi Agent loop and generated embedded bundle | JavaScript; requires a platform bridge |
| `Contracts/` | Language-neutral JSON schemas for persisted and exchanged data | Reimplementable by Windows/Android adapters |
| `Resources/` | Model catalog and runtime licenses | Shared data, not platform code |
| `Apple/` | Workspace, model files/download, HTTP/Keychain, Mac transport, Markdown and JavaScriptCore host | Shared Apple implementation; not a Windows/Android port |

Core does not import application screens. The inference API does not import llama, Metal, Security or UI frameworks. Native inference implementations live under `Backends/` and platform application composition lives under `Apps/`.
