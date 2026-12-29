import Foundation

enum CloudRoute: String, CaseIterable, Identifiable {
    case codex = "relay:codex"
    case flash = "relay:deepseek-flash"
    case pro = "relay:deepseek-v4-pro"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .codex: return "Codex"
        case .flash: return "DeepSeek Flash"
        case .pro: return "DeepSeek V4 Pro"
        }
    }
    var model: SharedModel { SharedModel(id:id,name:title,bytes:0,provider: self == .codex ? "OpenAI" : "DeepSeek") }

    static let keyID = UUID(uuidString:"58F63C7C-C284-4562-B951-37B67D6D83BC")!
    // Keep discovery and execution on the same CLI throughout this launch.
    static let cli: URL? = {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let desktop = "ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
        return [URL(fileURLWithPath:"/Applications").appendingPathComponent(desktop),
                home.appendingPathComponent("Applications").appendingPathComponent(desktop),
                home.appendingPathComponent(".local/bin/codex"),
                URL(fileURLWithPath:"/opt/homebrew/bin/codex"),
                URL(fileURLWithPath:"/usr/local/bin/codex"),
                URL(fileURLWithPath:"/Applications/Codex.app/Contents/Resources/codex")]
            .first { FileManager.default.isExecutableFile(atPath:$0.path) }
    }()

    func profile() -> APIProfile {
        var profile = APIProfile(openAI:false)
        profile.base = "https://api.deepseek.com"
        profile.model = String(id.dropFirst("relay:".count))
        return profile
    }

    typealias Progress = @MainActor @Sendable (String) -> Void

    // Only forward lifecycle labels and aggregate counts. No CLI content or identifiers.
    static func progressLabel(_ line: String) -> String? {
        guard let event = try? JSONSerialization.jsonObject(with:Data(line.utf8)) as? [String:Any] else { return nil }
        switch event["type"] as? String {
        case "thread.started": return "Codex 已创建会话"
        case "turn.started": return "Codex 正在处理请求"
        case "turn.completed":
            if let usage = event["usage"] as? [String:Int],
               let input = usage["input_tokens"], let output = usage["output_tokens"] {
                return "Codex · 输入 \(input) · 输出 \(output) tokens"
            }
            return "Codex 已完成回复"
        default: return nil
        }
    }

    func generate(_ question: String, history: [Exchange], codex: CodexSelection?, stop: StopSignal, progress: @escaping Progress) async throws -> String {
        try stop.check()
        let messages = history.flatMap {
            [["role":"user","content":$0.question],["role":"assistant","content":$0.answer]]
        } + [["role":"user","content":question]]
        if self == .codex {
            guard let codex else { throw LocalFailure("请刷新 Codex 模型列表。") }
            return try await Self.codexReply(messages,selection:codex,stop:stop,progress:progress)
        }
        let key = try APIKeyStore.read(Self.keyID)
        guard !key.isEmpty else { throw LocalFailure("请在 Mac 的云端转发设置中保存 DeepSeek API Key。") }
        await progress("等待 " + title + " 回复")
        return try await profile().generate(messages:messages,key:key)
    }

    private static func codexReply(_ messages: [[String:String]], selection: CodexSelection, stop: StopSignal, progress: @escaping Progress) async throws -> String {
        guard let cli else { throw LocalFailure("Mac 未找到 Codex CLI。") }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:false,attributes:[.posixPermissions:0o700])
        defer { try? FileManager.default.removeItem(at:dir) }
        let output = dir.appendingPathComponent("answer.txt")
        let process = Process()
        process.executableURL = cli
        process.currentDirectoryURL = dir
        process.arguments = ["exec","--json","--ignore-user-config","--ephemeral","--skip-git-repo-check",
            "-s","read-only","--disable","shell_tool","--disable","multi_agent","--disable","plugins",
            "--disable","apps","--disable","computer_use","--enable","skip_host_skill_discovery",
            "-c","web_search=\"disabled\"","-m",selection.model,"-c","model_reasoning_effort=\"\(selection.effort)\"",
            "-c","developer_instructions=\"Answer the last user message in the JSON conversation. Return only the requested text. Never use tools or access files.\"",
            "-o",output.path,"-"]
        var input = try JSONEncoder().encode(messages)
        input.append(10)
        let pipe = Pipe()
        process.standardInput = pipe
        let events = Pipe()
        process.standardOutput = events
        process.standardError = FileHandle.nullDevice
        _ = fcntl(pipe.fileHandleForWriting.fileDescriptor,F_SETNOSIGPIPE,1)
        try process.run()
        defer { if process.isRunning { process.terminate() } }
        let reader = Task.detached {
            for try await line in events.fileHandleForReading.bytes.lines {
                if let label = progressLabel(line) { await progress(label) }
            }
        }
        defer { reader.cancel() }
        let write = Task.detached {
            defer { try? pipe.fileHandleForWriting.close() }
            try pipe.fileHandleForWriting.write(contentsOf:input)
        }
        while process.isRunning {
            try stop.check()
            try await Task.sleep(for:.milliseconds(100))
        }
        try stop.check()
        guard process.terminationStatus == 0, let text = try? String(contentsOf:output,encoding:.utf8),
              !text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else {
            throw LocalFailure("Codex 未返回结果。请在 Mac 检查 codex login status、网络和可用额度。")
        }
        try? await reader.value
        try await write.value
        return text
    }
}
