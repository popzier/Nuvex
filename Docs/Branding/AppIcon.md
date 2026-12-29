# Nuvex App Icon

## iPhone

The iPhone home screen uses a black N on opaque white. [RenderPhoneIcon.swift](../../Scripts/RenderPhoneIcon.swift) draws the same vector outline as the white Mac menu bar mark. Run from the repository root on macOS.

```sh
mkdir -p .build
swiftc Apps/macOS/MenuBarMark.swift Scripts/RenderPhoneIcon.swift -o .build/RenderPhoneIcon
.build/RenderPhoneIcon
```

Asset: [AppIcon.png](../../Apps/iOS/Assets.xcassets/AppIcon.appiconset/AppIcon.png)

The production asset is an opaque 1024 × 1024 PNG. iOS uses it through the AppIcon asset catalog.

## Mac application

The [Mac icon](../../Apps/macOS/AppIcon.png) uses the same black N on opaque white as iPhone. `RenderPhoneIcon.swift` updates both platform assets from one vector outline. `Scripts/build-mac-host.sh` generates the Mac icon sizes and ICNS from this file. The panel header displays the application icon. The menu bar continues to use the white mark on transparent background.

## Generation prompt

Use case: logo-brand. Asset type: production iOS and macOS app icon for Nuvex, an independent AI assistant. Create ONE finished square icon artwork, straight-on, filling the entire image edge to edge. A distinctive sculptural abstract uppercase N constructed from two precise interlocking diagonal folded ribbons, smoothly machined translucent blue glass and titanium, electric cyan along the upper left surfaces transitioning subtly to indigo on lower right surfaces. Strong simple geometric silhouette and generous negative space; mark centered occupying approximately 65 percent of the canvas. Premium understated futuristic technology aesthetic, crisp clean edges, controlled luminous highlights and very subtle ambient bloom, excellent legibility at 32 pixels. Background: opaque almost-black midnight navy, very subtle radial illumination behind the mark. Restrained depth and beautiful material rendering. No text, no wordmark, no small decorative details, no circuits, no stars, no mockup, no devices, no external framing, no border, no rounded-square container: the square background must extend all the way to all four image edges, iOS will apply its own corner mask. Output a square 1024 by 1024 opaque app icon.
