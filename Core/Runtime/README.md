# Shared app runtime

`native-sdk.js` is the canonical JavaScript definition of app state, node construction, event registration, navigation, storage access and outbound host-request data. It contains no native device implementation or renderer.

The Apple JavaScriptCore adapter lives in `Core/Apple/NativeScript.swift`. Its UI renderer and permissions/device adapters live in `Apps/iOS/`. A Windows or Android implementation must supply equivalent isolated execution, persistence, rendering and authorized host services; exposing unrestricted filesystem or network globals is not equivalent to this contract.

```sh
python3 Scripts/generate-native-sdk.py
node --test Tests/NativeSDKRuntime.test.mjs
```

The generated `Core/Apple/NativeSDKSource.swift` is checked in to avoid runtime filesystem assumptions in signed app bundles. Do not edit it directly. `--check` verifies that it matches the canonical JavaScript file.
