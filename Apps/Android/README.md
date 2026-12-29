# Android integration boundary

This directory reserves the Android application entry point. No Android application, Gradle project or JNI backend is implemented yet, and no UI framework choice is imposed.

Reuse `Core/AgentRuntime` and `Core/Runtime` through the chosen isolated JavaScript host and implement `Core/Contracts` in the platform's language. Supply rendering, app-private persistence, secure credential storage, HTTP authorization and Android permissions/device services. A JNI/NDK inference adapter belongs under `Backends/<backend>/Android`.

SwiftUI, JavaScriptCore, Keychain and Metal in `Core/Apple` and `Apps/iOS` are platform implementations, not Android dependencies.
