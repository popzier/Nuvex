# iOS app

SwiftUI screens, application/session state, permissions and device capabilities live here. `NativeRuntime.swift` contains the SwiftUI renderer and iOS session adapter; JavaScript execution/validation is shared in `Core/Apple/NativeScript.swift`.

Open [Nuvex.xcodeproj](Nuvex.xcodeproj) in this directory or run `bash Scripts/build.sh simulator` from the repository root. Runtime resources come from `Core/Resources`, `Core/Runtime` and `Core/AgentRuntime`; app assets, privacy declarations and signing files remain in this directory.

Default backend registration: `InferenceComposition.swift`. `LocalChat` accepts an injected `InferenceBackend`.
