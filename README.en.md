<p align="center">
  <a href="README.md">简体中文</a> · <strong>English</strong>
</p>

<p align="center">
  <img src="Apps/iOS/Assets.xcassets/AppIcon.appiconset/AppIcon.png" width="104" height="104" alt="Nuvex">
</p>

<h1 align="center">Nuvex</h1>

<p align="center">
  <strong>Describe an idea and let AI build a native mini-app you can run on your iPhone.</strong><br>
  Run a model on your iPhone, pair with a Mac on your local network, or connect to a compatible HTTPS API.
</p>

<p align="center">
  <a href="https://github.com/popzier/Nuvex/actions/workflows/checks.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/checks.yml/badge.svg?branch=main" alt="Checks and unit tests"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/ios-simulator.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/ios-simulator.yml/badge.svg?branch=main" alt="iOS Simulator debug build"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/ios-device.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/ios-device.yml/badge.svg?branch=main" alt="Unsigned iOS device release build"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/macos.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/macos.yml/badge.svg?branch=main" alt="macOS release build"></a>
</p>

<p align="center">
  <a href="Docs/Usage.md">User guide</a> ·
  <a href="Docs/Development.md">Development</a> ·
  <a href="Docs/NativeSDK.md">Native SDK</a> ·
  <a href="Docs/Architecture.md">Architecture</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

## Try Nuvex

| Platform | Version | Get started |
| --- | --- | --- |
| iPhone · iOS 17+ | Nuvex - Local AI Studio v1.1 | [Join the TestFlight beta](https://testflight.apple.com/join/nWdj3PVZ). Availability depends on Apple’s processing, external beta review, and open testing slots. |
| Mac · macOS 15+ | Nuvex Mac v1.1 | Download the Universal ZIP from [GitHub Releases](https://github.com/popzier/Nuvex/releases/tag/v1.1). Unzip it, move `Nuvex Mac.app` to Applications, and launch it from there. Look for its icon in the menu bar. |

The Mac app uses an ad hoc signature and has not been notarized by Apple. macOS may block it on first launch. Check the SHA-256 checksum on the release page or [build from source](#mac-companion). The download does not include model weights.

To test a build, switch models mid-conversation, reopen a mini-app you saved, or [pair your iPhone with a Mac](Docs/Usage.md#nuvex-mac-菜单栏推理) on the same network and try stopping a streaming reply.

Please [report issues](https://github.com/popzier/Nuvex/issues) with your device model, OS version, build number, and steps to reproduce. Remove API keys, pairing codes, and private conversations from screenshots and logs before sharing them.

## Build your first mini-app

Tap **+** in the app library, choose a model, and try this prompt.

> Make a water tracker. Add 250 mL each time I tap a button, show how much I’ve had today, and let me undo the last entry.

Preview the result, ask the model to change the layout, or open the code editor. Once you save the mini-app, you can reopen it from the library without loading the model again. For working examples, see the [water tracker](Docs/Examples/DrinkLog.js) and [walking log](Docs/Examples/WalkLog.js).

## Features

- **Chat** supports image questions, on-device text recognition, Markdown replies, and copying code blocks. Sending an image directly to a model requires a vision-capable HTTPS API.
- **Mini-apps** use Pi Agent to generate native screens. Edit the code, restore earlier versions, and keep each app’s data separate.
- **Games** can use multiple JavaScript files, imported assets, and offline 3D previews with Three.js. See the [game runtime](Core/GameRuntime/README.md).
- **Native SDK** includes forms, charts, storage, navigation, and permission controls for network and device access.
- **Inference** works with local GGUF models on iPhone, a paired Mac, the OpenAI API, or a compatible HTTPS endpoint.
- **Mac companion** lets you manage local models from the menu bar and optionally forward requests to cloud services.

Nuvex is under active development. The repository contains no model weights, API keys, or personal signing settings.

## Build from source

Use an Apple silicon Mac with the full Xcode installation, command line tools, and Python 3. Nuvex checks for availability before using iOS 26 APIs and has been tested with Xcode 27.0. The deployment targets are iOS 17 and macOS 15. For the full test suite and shared JavaScript builds, install Node.js 20 or later and npm.

Run the following command from the repository root.

```sh
open Apps/iOS/Nuvex.xcodeproj
```

Choose the `Nuvex` scheme and an ARM64 iPhone simulator. The repository includes static llama libraries for the device and simulator, so a standard build requires neither a model download nor a fresh build of llama.cpp.

To build for the simulator from the command line, run

```sh
bash Scripts/build.sh simulator
```

Local inference requires specific CPU instructions. Check the [development guide](Docs/Development.md) for architecture and dependency details before switching hardware. You can open saved mini-apps without loading a model.

## Install on an iPhone

In Xcode, select your development team under Signing & Capabilities and set a unique bundle ID if needed. You can also use the install script with your own team ID, bundle ID, and device name.

```sh
DEVELOPMENT_TEAM=YOUR_TEAM_ID \
BUNDLE_ID=com.example.Nuvex \
bash Scripts/install.sh "YOUR_IPHONE_NAME"
```

The script uses your local development signing identity and requires a paired, reachable iPhone. A different bundle ID installs a separate copy of the app. For TestFlight uploads, follow the [TestFlight guide](Docs/TestFlight.md).

## Mac companion

Open [NuvexMac.xcodeproj](Apps/macOS/NuvexMac.xcodeproj) in Xcode, select the `NuvexMac` scheme and **My Mac**, then press ⌘R. The app appears in the menu bar. You can also run these commands from the repository root.

```sh
bash Scripts/build-mac-host.sh
open ".build/mac-host/Nuvex Mac.app" --args --models "$PWD/Models"
```

The first build may download the llama.cpp framework and verify its checksum. The [user guide](Docs/Usage.md) covers pairing, model configuration, and optional cloud forwarding.

## Checks and tests

The badges above show [GitHub Actions](https://github.com/popzier/Nuvex/actions) results for `main`. CI builds a debug app for the iOS simulator, an unsigned release for iOS devices, and a release for macOS with local signature verification. Running on physical devices and testing pairing are separate steps.

```sh
# Run unit tests without a model, device, or third-party API key
bash Scripts/check-unit.sh

# Check the working tree before publishing
python3 Scripts/check-public-release.py

# Run checks, optional native kernel tests, and both iOS builds
bash Scripts/check.sh

# Build the Mac app and verify its signature
bash Scripts/build.sh macos
```

Device integration tests and inference experiments may require additional simulators, models, or hardware. See the [development guide](Docs/Development.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `Apps/iOS/` | iPhone app, chat, creation screens, and native runtime |
| `Core/Inference/` | Swift inference interfaces, cancellation, results, and backend registration |
| `Core/Apple/` | Shared Apple platform code for data, workspaces, JavaScriptCore, and networking |
| `Core/Runtime/` | Platform-independent JavaScript SDK for mini-apps |
| `Core/Contracts/` | Data formats and bridge contracts shared across languages |
| `Backends/` | Inference implementations, currently the llama.cpp adapter for Apple platforms |
| `Apps/macOS/` | Mac menu bar app, local inference, and optional cloud forwarding |
| `Apps/Windows/`, `Apps/Android/` | Integration notes for future clients. Neither client is implemented yet. |
| `Build/targets.json` | Source manifests for Apple apps and tests |
| `Core/AgentRuntime/` | Pi Agent source and JavaScript bundling configuration |
| `Scripts/` | Build, installation, validation, and benchmark scripts |
| `Tests/` | Device-independent tests, integration tests, and research experiments |
| `Vendor/` | llama.cpp headers, static libraries, and upstream licenses |
| `Docs/` | User guides, SDK reference, developer documentation, and research notes |

Most linked guides are in Simplified Chinese. Start with the [architecture overview](Docs/Architecture.md) to understand module dependencies or the [backend guide](Backends/README.md) to add an inference engine.

For on-device build settings and past performance measurements, see [inference and benchmarks](Docs/Inference.md) and the [measurement records](Docs/Measurements/README.md).

## Contributing

Read the [contributing guide](CONTRIBUTING.md) before submitting changes. The [privacy checklist](Docs/PrivacyReview.md) covers removing sensitive data and exporting a snapshot without Git history. Use Issues for bugs and feature requests. For sensitive reports, follow the [security policy](SECURITY.md).

## License

Nuvex’s own code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for details about third-party code, bundled dependencies, and model weights.
