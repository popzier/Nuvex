<p align="center">
  <a href="README.md">简体中文</a> · <strong>English</strong>
</p>

<p align="center">
  <img src="Apps/iOS/Assets.xcassets/AppIcon.appiconset/AppIcon.png" width="104" height="104" alt="Nuvex">
</p>

<h1 align="center">Nuvex</h1>

<p align="center">
  <strong>Run LLMs offline on your iPhone or use your Mac over the local network.</strong><br>
  Download or import a GGUF model. Pair your Mac by scanning a QR code, then switch models mid-conversation.
</p>

<p align="center">
  <a href="https://github.com/popzier/Nuvex/actions/workflows/checks.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/checks.yml/badge.svg?branch=main" alt="Checks and unit tests"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/ios-simulator.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/ios-simulator.yml/badge.svg?branch=main" alt="iOS Simulator debug build"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/ios-device.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/ios-device.yml/badge.svg?branch=main" alt="Unsigned iOS device release build"></a>
  <a href="https://github.com/popzier/Nuvex/actions/workflows/macos.yml"><img src="https://github.com/popzier/Nuvex/actions/workflows/macos.yml/badge.svg?branch=main" alt="macOS release build"></a>
</p>

<p align="center">
  <a href="#nuvex-mac">Nuvex Mac</a> ·
  <a href="Docs/Usage.md">User guide</a> ·
  <a href="Docs/Development.md">Development</a> ·
  <a href="Docs/NativeSDK.md">Native SDK</a> ·
  <a href="Docs/Architecture.md">Architecture</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center">
  <img src="Docs/Showcase/Nuvex-en.gif" width="720" alt="Run Qwen3.5-0.8B on the iPhone simulator and continue the same chat with Qwen3.5-2B on the Mac.">
</p>

<p align="center">
  <a href="Docs/Showcase/Nuvex-en.mp4">Watch the 19-second HD video</a><br>
  <sub>Recorded with the iOS 26 simulator and the inference service on the same Mac. The demo uses a substitute Chinese font and is edited for length. Speeds differ on a physical iPhone.</sub>
</p>

<details>
<summary>View four full-resolution screenshots</summary>

<p align="center">
  <a href="Docs/Showcase/gguf.png"><img src="Docs/Showcase/gguf.png" width="23%" alt="Local models"></a>
  <a href="Docs/Showcase/phone.png"><img src="Docs/Showcase/phone.png" width="23%" alt="On-device chat"></a>
  <a href="Docs/Showcase/picker.png"><img src="Docs/Showcase/picker.png" width="23%" alt="Model picker"></a>
  <a href="Docs/Showcase/mac.png"><img src="Docs/Showcase/mac.png" width="23%" alt="Mac reply"></a>
</p>

</details>

## Try Nuvex

| Platform | Version | Get started |
| --- | --- | --- |
| iPhone · iOS 17+ | Nuvex - Local AI Studio v1.1 | [Join the TestFlight beta](https://testflight.apple.com/join/nWdj3PVZ). Availability depends on Apple’s processing, external beta review, and open testing slots. |
| Mac · macOS 15+ | Nuvex Mac v1.1 | Download the Universal ZIP from [GitHub Releases](https://github.com/popzier/Nuvex/releases/tag/v1.1). Unzip it, move `Nuvex Mac.app` to Applications, and launch it from there. Look for its icon in the menu bar. |

The Mac app uses an ad hoc signature and has not been notarized by Apple. macOS may block it on first launch. Check the SHA-256 checksum on the release page or [build from source](#build-nuvex-mac-from-source). The download does not include model weights.

Please [report issues](https://github.com/popzier/Nuvex/issues) with your device model, OS version, build number, and steps to reproduce. Remove API keys, pairing codes, and private conversations from screenshots and logs before sharing them.

## Two ways to run local models

| | On iPhone | On your Mac |
| --- | --- | --- |
| Model storage | iPhone | Mac |
| Connection | Chat offline once the model is installed | Keep both devices on the same local network and your Mac awake |
| Setup | In Settings → Local Models, download or import a supported GGUF file | Enable local network sharing in [Nuvex Mac](#nuvex-mac) and scan the QR code with your iPhone |

Try asking your iPhone model for three photo titles based on a description. Tap the model name below the message field, switch to a Mac model, and ask it to translate the second title. Neither local mode requires a cloud API key. If the Mac disconnects, Nuvex won’t automatically switch to the cloud.

## Nuvex Mac

Nuvex Mac is a macOS menu bar app. When a model is too large for your iPhone, keep the GGUF files on your Mac and use its memory and processing power to run the model. Ask a question on your iPhone and watch the reply stream into the same conversation.

<p align="center">
  <a href="Docs/Showcase/mac-models.png"><img src="Docs/Showcase/mac-models.png" width="400" alt="Nuvex Mac Local Models panel with two models selected and Metal enabled"></a><br>
  <sub>Local Models preview · Choose which models your iPhone can use before turning on sharing.</sub>
</p>

1. **Choose models.** Click the Nuvex menu bar icon, open Local Models (本地模型), and select your GGUF folder. Check the models you want to share. Metal is the default, with CPU inference also available.
2. **Pair your iPhone.** Connect both devices to the same local network. Under Device Connection (设备连接), turn on Local Network Sharing (局域网共享). On your iPhone, open Settings → Mac Inference and scan the QR code. The single-use code expires after five minutes.
3. **Continue chatting.** Keep your Mac awake and select a shared model on your iPhone. Each request sends your prompt and up to four recent turns to your Mac. You can stop generation, unload the model, or unpair your phone from the menu bar.

Local network sharing is off at launch. Turning it off preserves the pairing, so you can reconnect by turning it back on. See [supported models and pairing instructions](Docs/Usage.md#nuvex-mac-菜单栏推理) (in Chinese).

**Cloud forwarding is optional and off by default.** If you enable forwarding on your Mac and select Codex or DeepSeek on your iPhone, requests go to that provider and count against the account configured on your Mac.

## More features

- **Chat** offers streaming replies, a stop button, Markdown, and code copying. Recognize text in images on-device or send images directly to a vision-capable HTTPS API.
- **Model management** lets you download or import local models and tune inference settings on your iPhone.
- **Optional providers** include the OpenAI API and compatible HTTPS endpoints accessible directly from your iPhone.
- **Mini-apps and games** let you build with Pi Agent, edit code, restore versions, and preview [JavaScript games](Core/GameRuntime/README.md). The [native SDK](Docs/NativeSDK.md) supports forms, charts, storage, navigation, and device permissions. See the [water tracker](Docs/Examples/DrinkLog.js) and [walking log](Docs/Examples/WalkLog.js).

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

## Build Nuvex Mac from source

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

Nuvex’s own code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for bundled dependencies and [model licenses](MODEL_LICENSES.md) for upstream terms, quantization sources, and checksums.
