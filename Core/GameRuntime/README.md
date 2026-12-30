# Game runtime

Browser JavaScript projects run inside an isolated WKWebView while the host remains SwiftUI. Three.js 0.180.0 and its addons are bundled for offline ES-module imports. Standard HTML, CSS, DOM, Canvas, WebGL, pointer events and requestAnimationFrame are available.

Run `npm ci --prefix Core/GameRuntime --ignore-scripts` then `node Core/GameRuntime/build.mjs` to reproduce `Bundled/three`. The upstream MIT license is included. `Starter` is an original silent 3D collection game demonstrating modules, raycasting, orbit controls, restart and per-game localStorage.

Normal chat-based creation starts from `ProjectStarter`, a neutral module workspace with no preset gameplay. Only the explicit “try 3D game” sample starts from `Starter`. User goals are carried separately from the rolling tool transcript, including stopped turns. Publishing requires a successful `run_game` script that returns `{passed:true,...evidence}` for the requested behavior; successful rendering alone is insufficient. Stopping still rolls back unpublished draft files, and continuing retries the original goal against the current published project.

The mobile runtime loads browser-ready modules. Node.js scripts and npm installation do not run on the phone. Additional browser libraries can be placed in the project and imported locally. Remote network access is disabled in this initial runtime. Game code can only load files in its own workspace and the bundled engine.

Upstream engine and installation documentation: https://github.com/mrdoob/three.js/tree/r180 and https://threejs.org/manual/#en/installation.
