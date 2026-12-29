# Windows integration boundary

This directory reserves the Windows application entry point. No Windows client or backend is implemented yet, and no UI framework choice is imposed.

Reuse `Core/AgentRuntime` and `Core/Runtime` where the chosen JavaScript host permits it, and implement `Core/Contracts` in the platform's language. Supply the renderer, isolated script execution, storage, secret storage, network authorization and device-capability adapters. Native inference code belongs under `Backends/<backend>/Windows`, not in the client screens.

The current `Core/Apple` implementation cannot be copied as a Windows adapter without replacing its Apple framework dependencies.
