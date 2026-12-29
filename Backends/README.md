# Inference backends

`LlamaCpp/Apple/` is the current native implementation. New inference libraries belong in sibling directories rather than in `Core/Inference` or application views.

## Adding a backend

1. Implement the public `InferenceBackend` contract. Use a stable unique ID, describe accepted model formats, and reject unsupported model requests.
2. Honor `InferenceCancellation`, publish complete output prefixes and release resident resources from `unload()`. Serialize access to model state, normally with an actor or an equivalent worker boundary.
3. Keep library-specific configuration in `request.backendOptions[descriptor.id]`. CPU threads, Metal, quantization caches and speculative decoding are not common API requirements.
4. Put native dependencies, build instructions and license notices beside the backend. Add the Apple source paths to `Build/targets.json` and to each supported Xcode target (`Nuvex` for iOS, `NuvexMac` for macOS).
5. Register the implementation at the platform composition root. iOS uses `Apps/iOS/InferenceComposition.swift`; the Mac worker accepts an injected `InferenceBackend`.
6. Add tests for cancellation, streaming prefixes, malformed/unsupported requests, repeat generation, unload/reload and required usage fields.

A model format not handled by today's GGUF library also needs catalog/import/selection support in the application. An API implementation alone does not add a new model picker or UI setting panel.

## Existing llama adapter

- `LlamaCppBackend.swift`: llama model/context lifetime, sampling, caches and native execution.
- `LlamaBackend.swift`: generic request/result translation and the existing UI/benchmark compatibility layer.
- `Engine.swift`: historical type alias for standalone research tools.

The compatibility layer preserves current Sampling/MTP and benchmark diagnostics. New implementations do not implement those legacy types. The generic llama request requires a file location and GGUF architecture metadata; options can be partial and unspecified values use current defaults. Seeded sampling is only accepted in builds that include that capability.

The HTTP model client and Mac LAN transport are currently Apple adapters under `Core/Apple`; they have not been presented as new inference implementations in the registry. No alternative backend or additional platform client is included by this refactor.
