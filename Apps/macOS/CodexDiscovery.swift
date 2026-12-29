import Foundation

enum CodexDiscovery {
    private struct Page: Decodable {
        struct Entry: Decodable {
            struct Level: Decodable { let reasoningEffort: String }
            let model: String
            let displayName: String
            let defaultReasoningEffort: String
            let supportedReasoningEfforts: [Level]
            let isDefault: Bool
            let hidden: Bool?
        }
        let data: [Entry]
        let nextCursor: String?
    }

    // Query the installed CLI over a private stdio connection. No conversation is created.
    static func fetch() async throws -> CodexCatalog {
        guard let cli = CloudRoute.cli else { throw LocalFailure("未找到 Codex CLI。") }
        let process = Process(), input = Pipe(), output = Pipe()
        process.executableURL = cli
        process.currentDirectoryURL = FileManager.default.temporaryDirectory
        process.arguments = ["app-server","--stdio"]
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        let writer = input.fileHandleForWriting
        _ = fcntl(writer.fileDescriptor,F_SETNOSIGPIPE,1)
        try process.run()
        let timeout = Task {
            try await Task.sleep(for:.seconds(10))
            if process.isRunning { process.terminate() }
        }
        defer {
            timeout.cancel()
            try? writer.close()
            if process.isRunning { process.terminate() }
        }

        func send(_ method: String, id: Int? = nil, params: [String:Any] = [:]) throws {
            var request: [String:Any] = ["method":method]
            if let id { request["id"] = id; request["params"] = params }
            try writer.write(contentsOf:JSONSerialization.data(withJSONObject:request) + Data([10]))
        }
        try send("initialize",id:1,params:["clientInfo":["name":"nuvex","title":"Nuvex","version":"1.0"]])
        var pending = 1
        var options = [CodexOption]()
        var preferred: CodexSelection?
        var cursors = Set<String>()
        for try await line in output.fileHandleForReading.bytes.lines {
            try Task.checkCancellation()
            guard let envelope = try? JSONSerialization.jsonObject(with:Data(line.utf8)) as? [String:Any],
                  envelope["id"] as? Int == pending else { continue }
            guard let result = envelope["result"] as? [String:Any] else {
                throw LocalFailure("Codex 查询失败，请检查 CLI 登录和版本。")
            }
            var params: [String:Any] = ["limit":100,"includeHidden":false]
            if pending == 1 {
                try send("initialized")
            } else {
                let page = try JSONDecoder().decode(Page.self,from:JSONSerialization.data(withJSONObject:result))
                for item in page.data where item.hidden != true && !item.model.isEmpty {
                    let efforts = item.supportedReasoningEfforts.map(\.reasoningEffort)
                    guard let first = efforts.first, !options.contains(where:{ $0.id == item.model }) else { continue }
                    let option = CodexOption(id:item.model,name:item.displayName,efforts:efforts,
                        defaultEffort:efforts.contains(item.defaultReasoningEffort) ? item.defaultReasoningEffort : first)
                    options.append(option)
                    if item.isDefault { preferred = option.initial }
                }
                guard let cursor = page.nextCursor, !cursor.isEmpty else {
                    guard let selection = preferred ?? options.first?.initial else {
                        throw LocalFailure("Codex 没有返回可用模型，请检查登录。")
                    }
                    return CodexCatalog(models:options,selection:selection)
                }
                guard cursors.insert(cursor).inserted else { throw LocalFailure("Codex 模型分页异常。") }
                params["cursor"] = cursor
            }
            pending += 1
            try send("model/list",id:pending,params:params)
        }
        throw LocalFailure("查询 Codex 超时或 CLI 已退出，请重试。")
    }
}
