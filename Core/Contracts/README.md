# Shared contracts

These files describe data boundaries, not a particular UI toolkit or inference library.

- `inference-v1.schema.json`: the Codable request/result used by `NuvexInference`. Backend IDs scope implementation-specific scalar options. Diagnostics are optional opaque base64-encoded bytes.
- `agent-bridge-v1.schema.json`: `nativeRequest` / `PiNative.resolve` messages used by the embedded JavaScript agent. Requests are `{id, kind, payload}` objects; replies are the argument tuple `[id, {value: ...}]` or `[id, {error: ...}]` passed to `PiNative.resolve`. A platform supplies inference, file access and status handling.
- `native-frame-v1.schema.json`: render-node trees and authorized host-request data returned by the app runtime. `state` and `collections` are JSON strings; `wake` is a Unix-millisecond timer deadline. The platform supplies the renderer and device authorization.
- `app-manifest-v1.schema.json`: the existing `app.json` format. `updated` uses Apple's reference-date seconds (2001-01-01 UTC), not Unix seconds; adapters must convert explicitly. SF Symbol names in suggested icons are Apple identifiers and require a platform-specific mapping or fallback.

Existing Mac pairing, POST routes and NDJSON responses retain their current wire format. Their implementation is in `Core/Apple/MacProtocol.swift`; this refactor does not add a new server endpoint or change saved data.

Windows and Android can reuse the JavaScript bundle and implement these contracts in their native language. The SwiftUI renderer, Keychain, JavaScriptCore host and Metal/llama adapter are not portable implementations of those platforms.
