# Embedded pi runtime

Uses the actual `@mariozechner/pi-agent-core` 0.73.1 `runAgentLoop` in iOS JavaScriptCore. The Node-based pi coding CLI is not embedded. Pi manages tool validation, execution and continuation; Swift provides the GGUF inference transport and sandboxed HTML tools.

Build the checked-in runtime resource:

```sh
cd Core/AgentRuntime
npm ci
node build.mjs
```

`pi-ai-local.js` exposes pi-ai's original argument validator and event streams, leaving cloud transports out of the bundle. All inference goes to the existing native Engine. A small JSON response protocol adapts local model text into pi assistant/tool messages; it retries malformed JSON once. JSON-only structuredClone and UTF-8 TextEncoder shims support JavaScriptCore. The agent has a 12-round budget. Runtime and TypeBox MIT licenses are included in the app.

Projects: `Application Support/Conversations/<UUID>/conversation.json`, `agent.json`, and `files/*.html`. Existing `sessions.json` remains the history index. New chats get independent folders. HTML is limited to 24 KB/file and 32 files/project; paths and symlinks cannot escape a project. Inline CSS/JS is supported. Preview uses a nonpersistent WKWebView, blocks external navigation/network requests, and has no native JavaScript bridge.

First version uses 4096 model context / 1536 output tokens per inference. Large pages or accumulated tool history can exceed the local context; errors are shown in chat, previously saved pages remain available. iOS/CPU model throughput is separate from simulator performance.
