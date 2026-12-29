# Nuvex Mac

Open [NuvexMac.xcodeproj](NuvexMac.xcodeproj), select the shared **NuvexMac** scheme and **My Mac**, then press ⌘R. Look for the app in the menu bar. The deployment target is macOS 15. The default build uses local ad hoc signing.

From the repository root, the CLI builds the same target in Release mode.

```sh
bash Scripts/build.sh macos
open ".build/mac-host/Nuvex Mac.app" --args --models "$PWD/Models"
```

The first build runs `Scripts/smoke.sh --prepare-only` to fetch the pinned llama.cpp archive and verify its SHA-256 digest. Subsequent builds reuse the framework under `.build/binary`. Xcode embeds and signs the framework. The app bundles its icons and licenses without model weights.

The menu bar UI, LAN listener, child processes and opt-in cloud relay live here. Shared Apple code lives in `Core/Apple`. The worker accepts an `InferenceBackend` and defaults to `LlamaCppBackend`. Keep the target's Compile Sources phase aligned with `macos` in [Build/targets.json](../../Build/targets.json). Run `python3 Tests/TestArchitecture.py` from the repository root to check both Apple projects.
