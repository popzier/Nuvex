# NuvexInference

This Foundation-only package defines the inference boundary:

- `InferenceBackend`: descriptor, asynchronous generation and resource unloading.
- `InferenceRequest`: model reference, prompt/history, common generation parameters and namespaced backend options.
- `InferenceEvent`: loading, input progress and the complete output prefix plus token count. Output is not a delta.
- `InferenceCancellation`: thread-safe, idempotent cancellation with reentrant native-abort callbacks.
- `InferenceResult`: text, usage, finish reason and optional backend-owned diagnostics.
- `InferenceBackendRegistry`: explicit registration and selection; duplicate IDs and unknown IDs are errors, never silent fallbacks.

```sh
swift test --package-path Core/Inference --scratch-path .build/inference-tests
```

The package tests use a fixture backend with no llama library or model weights. They check streaming, cancellation before/during generation, callbacks, registry errors, unloading and request serialization.

Current Apple targets compile the API source from `Build/targets.json`; the package is also independently buildable. Runtime loading of arbitrary binary plugins is not implemented. Backend source contributions are wired explicitly at the app composition root.
