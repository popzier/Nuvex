import Foundation
import JavaScriptCore

@MainActor
final class PiRuntime {
    private let context = JSContext()!
    private var finish: CheckedContinuation<String, Error>?
    private var infer: ((String) async throws -> String)?
    private var workspace: CodingWorkspace?
    private var status: ((String) -> Void)?
    private var onWrite: (() -> Void)?
    private var sdkSections = Set<String>()
    private var wrote = false
    private var firstIcon: IconDesign?
    private var rejectedSource: String?
    private var authoringRequest = ""
    private var stop: StopSignal?

    func run(question: String, workspace: CodingWorkspace, stop: StopSignal,
             status: @escaping (String) -> Void,
             onWrite: @escaping () -> Void,
             infer: @escaping (String) async throws -> String) async throws -> String {
        self.onWrite = onWrite
        self.workspace = workspace; self.infer = infer; self.status = status; self.stop = stop
        sdkSections = []; wrote = false; firstIcon = nil; rejectedSource = nil; authoringRequest = question
        context.exceptionHandler = { [weak self] _, exception in
            self?.complete(.failure(LocalFailure(exception?.toString() ?? "pi 运行失败")))
        }
        let request: @convention(block) (String) -> Void = { [weak self] json in
            Task { @MainActor [weak self] in await self?.handle(json) }
        }
        context.setObject(request, forKeyedSubscript: "nativeRequest" as NSString)
        guard let url = Bundle.main.url(forResource: "PiAgent", withExtension: "js") else { throw LocalFailure("缺少 pi 运行时") }
        context.evaluateScript(try String(contentsOf: url, encoding: .utf8))
        if let exception = context.exception { throw LocalFailure(exception.toString()) }
        let saved = (try? Data(contentsOf: workspace.state)).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [[String: Any]] ?? []
        return try await withCheckedThrowingContinuation { continuation in
            finish = continuation
            context.objectForKeyedSubscript("PiNative").invokeMethod("run", withArguments: [question, saved])
        }
    }
    private func complete(_ result: Result<String, Error>) {
        guard let continuation = finish else { return }
        finish = nil; infer = nil; status = nil
        continuation.resume(with: result)
    }
    // Load the same skill used by Codex from the signed app bundle.
    // Only page authoring goes through this adapter, never ordinary chat.
    private static func sdk() throws -> SDKDocument {
        guard let url = Bundle.main.url(forResource:"NativeSDK",withExtension:"md") else {
            throw LocalFailure("缺少 SDK 文档，请重新构建应用")
        }
        return try SDKDocument(String(contentsOf:url,encoding:.utf8))
    }
    private static let pageDesign: String = {
        guard let url = Bundle.main.url(forResource: "SKILL", withExtension: "md", subdirectory: "apple-liquid-glass"),
              let file = try? String(contentsOf: url, encoding: .utf8),
              let body = file.range(of: "\n---\n") else { return "" }
        return String(file[body.upperBound...])
    }()

    private func nativeResponse(_ messages: [[String:Any]], project: CodingWorkspace,
                                infer: (String) async throws -> String) async throws -> String {
        if wrote { return #"{"answer":"已保存 main.js，可以预览或运行。"}"# }
        let start = messages.lastIndex { $0["role"] as? String == "user" } ?? 0
        let attempts = messages.dropFirst(start).filter { $0["role"] as? String == "toolResult" && $0["toolName"] as? String != "read_sdk" }
        let issue = (attempts.last?["content"] as? [[String:Any]])?.first?["text"] as? String ?? ""
        let repairIssue = issue.contains("toFixed")
            ? issue + "\nTextField 的值是字符串，不能对它直接调用 toFixed。先用 Number(state.value) 转成数值，对整个计算结果加括号后再调用 toFixed，例如 (numberExpression).toFixed(2)。保持输入 State 为字符串。修复这个实际报错，不要原样提交失败代码。"
            : issue
        guard attempts.count < 3 else { throw LocalFailure("生成的代码未通过检查。"+issue) }
        let current = try project.file("main.js")
        let source = FileManager.default.fileExists(atPath: current.path) ? try String(contentsOf: current, encoding: .utf8) : ""
        if !source.isEmpty { status?("读取 main.js · \(source.utf8.count) 字节") }
        if !Self.pageDesign.isEmpty { status?("载入 Liquid Glass 设计规范") }
        status?(attempts.isEmpty ? (source.isEmpty ? "编写原生界面" : "修改原生界面") : "修复脚本 · 第 \(attempts.count) 次")

        let question = messages[start]["content"] as? String ?? ""
        let sdk = try Self.sdk()
        sdkSections.formUnion(sdk.selected(for:question + "\n" + source + "\n" + issue))
        status?("读取 SDK · " + sdk.sections.filter { sdkSections.contains($0.id) }.map(\.id).joined(separator:", "))
        let prompt = """
        Write ONLY complete plain JavaScript for the native iPhone app requested by the user. This is a custom JavaScriptCore runtime, NOT React or React Native. All SDK functions are already globals. No HTML, DOM, imports, exports, JSX, React, hooks or explanation.
        USER REQUEST:
        \(question)
        \(NativeScript.requiresLiveInput(question) ? "必须实时更新：输入变化后立即显示结果，不能要求点击按钮。State 只保存原始输入，在 render() 内根据输入计算显示值。不要为派生结果设置一个只由按钮更新的 State。" : "")
        \(NativeScript.requiresManualSave(question) ? "如有草稿与保存：输入控件修改草稿，只有保存事件才更新独立的已保存 State。编辑草稿不得覆盖已保存内容。" : "")
        Implement the requested functionality and labels. SDK documentation describes available components, not an app to copy. For edits, preserve unrelated working features and existing State keys. User requests take priority over reference material.
        SDK chapter index:
        \(sdk.index)
        Included SDK chapters:
        \(sdk.read(sdkSections))
        If another API is needed, return ONLY {"tool":"read_sdk","arguments":{"sections":["chapterID"]}} to load it before writing code. Request only missing chapters from the index. Otherwise output complete main.js. Never invent an API.
        Default design skill for new pages and UI edits. User style preferences take priority.
        \(Self.pageDesign)
        Current main.js (empty means new app):
        \(source)
        \(rejectedSource.map { "REJECTED CANDIDATE TO REPAIR:\n" + $0 } ?? "")
        \(repairIssue.isEmpty ? "" : "VALIDATION FAILURE (fix this candidate while preserving the requested functionality): " + repairIssue)
        \(source.isEmpty ? "For this new app, start main.js with one metadata comment // @icon SYMBOL PALETTE. Choose a bold, simple, flat monochrome iOS 17 SF Symbol matching the requested app and one palette from aqua orange violet mint rose indigo sky. No image generation." : "")
        Implement the USER REQUEST above. Output main.js only.
        """
        var code = try await infer(prompt)
        if let end = code.range(of: "</think>") { code = String(code[end.upperBound...]) }
        if let fence = code.range(of: "```(?:javascript|js)?\\s*", options: .regularExpression) {
            code = String(code[fence.upperBound...]).components(separatedBy: "```")[0]
        }
        code = code.trimmingCharacters(in:.whitespacesAndNewlines)
        if let data = code.data(using:.utf8),
           let call = try? JSONSerialization.jsonObject(with:data) as? [String:Any], call["tool"] as? String == "read_sdk" {
            return code
        }
        if source.isEmpty {
            let line = code.prefix { !$0.isNewline }
            firstIcon = try IconDesign.parse(line) ?? .automatic(for: project.app(), hint: question)
            if line.hasPrefix("// @icon ") { code = String(code.dropFirst(line.count)) }
        }
        let call: [String:Any] = ["tool":"write_file","arguments":["path":"main.js","content":code.trimmingCharacters(in:.whitespacesAndNewlines)]]
        return String(decoding: try JSONSerialization.data(withJSONObject: call), as: UTF8.self)
    }

    private func handle(_ json: String) async {
        guard finish != nil, let data = json.data(using: .utf8),
              let request = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let id = request["id"] as? Int, let kind = request["kind"] as? String,
              let payload = request["payload"] as? [String: Any] else { return }
        var reply: [String: Any]
        do {
            try stop?.check()
            guard let workspace else { throw LocalFailure("没有项目目录") }
            switch kind {
            case "infer":
                guard let infer, let ctx = payload["context"] as? [String: Any] else { throw LocalFailure("缺少推理上下文") }
                let history = ctx["messages"] as? [[String: Any]] ?? []
                if (try? workspace.app().native) == true {
                    let value = try await nativeResponse(history, project: workspace, infer: infer)
                    reply = ["value": value]
                    break
                }
                // Keep prior requests for intent, not old copies of the source or tool schemas.
                let start = history.lastIndex { $0["role"] as? String == "user" } ?? 0
                let requests = history.prefix(start).filter { $0["role"] as? String == "user" }.suffix(2)
                let messages = Array(requests) + Array(history.dropFirst(start))
                let tools = (ctx["tools"] as? [[String: Any]] ?? []).map { ["name": $0["name"] ?? "", "parameters": $0["parameters"] ?? [:]] }
                let body: [String: Any] = ["instructions": ctx["systemPrompt"] ?? "", "tools": tools, "messages": messages]
                let text = String(data: try JSONSerialization.data(withJSONObject: body, options: [.sortedKeys]), encoding: .utf8)!
                let prompt = """
                You are an HTML coding agent. Return ONLY one JSON object. For a tool: {"tool":"write_file","arguments":{"path":"index.html","content":"<!doctype html>..."}}. For completion: {"answer":"简短说明"}. Do not output markdown. Always save requested HTML with tools before answering. Use edit_file for small edits. Tool results are in messages. No external resources. Files: \(workspace.htmlFiles.map(\.lastPathComponent).joined(separator: ",")). For existing apps read the file before editing. Persist user data using localStorage.getItem/setItem with JSON. Keep storage keys stable.\n\(text)
                """
                status?(payload["repair"] as? Bool == true ? "修正工具调用格式" : "pi 正在规划页面")
                reply = ["value": try await infer(prompt)]
            case "tool":
                let name = payload["name"] as? String ?? ""
                let args = payload["args"] as? [String: Any] ?? [:]
                if name == "read_sdk", (try? workspace.app().native) == true {
                    let sdk = try Self.sdk()
                    guard let ids = args["sections"] as? [String], !ids.isEmpty,
                          ids.allSatisfy({ id in sdk.sections.contains { $0.id == id } }),
                          !Set(ids).subtracting(sdkSections).isEmpty else { throw LocalFailure("请选择尚未读取的 SDK 章节") }
                    sdkSections.formUnion(sdk.expanded(Set(ids)))
                    status?("读取 SDK · " + ids.joined(separator:", "))
                    reply = ["value":"已加载 SDK 章节：" + ids.joined(separator:", ")]
                    break
                }
                let file = (args["path"] as? String).map { String($0.prefix(80)) } ?? ""
                if name == "read_file" { status?("读取 " + file) }
                if name == "list_files" { status?("查看项目文件") }
                if (try? workspace.app().native) == true {
                    guard name == "write_file", let code = args["content"] as? String else { throw LocalFailure("无效的代码操作") }
                    status?("检查 main.js 和原生界面")
                    do {
                        _ = try await NativeScript.validateGenerated(code, project: workspace, request: authoringRequest)
                        status?("自动验证输入、按钮与页面导航")
                        let report = try await NativeScript.validateInteractions(code,project:workspace)
                        status?(report.summary)
                        recordAuthoringCheck(code, error: nil)
                    } catch {
                        status?("界面检查未通过")
                        rejectedSource = code
                        recordAuthoringCheck(code, error: error.localizedDescription)
                        throw error
                    }
                    try stop?.check()
                    if let firstIcon {
                        var item = try workspace.app()
                        if !item.usesCustomIcon {
                            item.suggestedIcon = firstIcon
                            try item.save(in:workspace)
                        }
                    }
                }
                let modifiesFile = name == "write_file" || name == "edit_file"
                if modifiesFile { status?("写入 " + file) }
                reply = ["value": try workspace.execute(name, args: args)]
                wrote = true
                if modifiesFile {
                    status?("已保存 " + file)
                    onWrite?()
                }
            case "status": reply = ["value": true]
            case "done":
                let messages = payload["messages"] as? [[String: Any]] ?? []
                try JSONSerialization.data(withJSONObject: messages).write(to: workspace.state, options: [.atomic, .completeFileProtection])
                let last = messages.last { $0["role"] as? String == "assistant" }
                if let error = last?["errorMessage"] as? String { throw LocalFailure(error) }
                let blocks = last?["content"] as? [[String: Any]] ?? []
                let text = blocks.compactMap { $0["text"] as? String }.joined(separator: "\n")
                complete(.success(text.isEmpty ? "本轮已结束，可在项目中查看已保存的 HTML。" : text))
                return
            case "failed": throw LocalFailure(payload["error"] as? String ?? "pi 执行失败")
            default: throw LocalFailure("未知的 pi 请求")
            }
        } catch {
            if stop?.stopped == true || kind == "infer" || kind == "done" || kind == "failed" {
                complete(.failure(error)); return
            }
            reply = ["error": error.localizedDescription]
        }
        context.objectForKeyedSubscript("PiNative").invokeMethod("resolve", withArguments: [id, reply])
    }

    private func recordAuthoringCheck(_ code: String, error: String?) {
        #if DEBUG
        guard ProcessInfo.processInfo.environment["QWEN_LOCAL_AGENT_ONLY"] == "1" else { return }
        let file = URL.cachesDirectory.appendingPathComponent("NativeAuthoringChecks.json")
        var rows = (try? Data(contentsOf:file)).flatMap { try? JSONSerialization.jsonObject(with:$0) } as? [[String:String]] ?? []
        rows.append(["outcome":error == nil ? "accepted" : "rejected", "error":error ?? "", "code":code])
        try? JSONSerialization.data(withJSONObject:rows,options:[.prettyPrinted]).write(to:file,options:.atomic)
        #endif
    }
}
