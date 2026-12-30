import Foundation
import JavaScriptCore
import UIKit

@MainActor
final class PiRuntime {
    private let context = JSContext()!
    private var finish: CheckedContinuation<String, Error>?
    private var infer: ((String) async throws -> String)?
    private var workspace: CodingWorkspace?
    private var status: ((String) -> Void)?
    private var onWrite: (() -> Void)?
    private var sdkSections = Set<String>()
    private var apiSkill = APISkillCatalog.Kind.app
    private var readSkills = Set<APISkillCatalog.Kind>()
    private var wrote = false
    private var firstIcon: IconDesign?
    private var rejectedSource: String?
    private var authoring = AuthoringContext(question: "")
    private var stop: StopSignal?
    private var requests = [UUID: Task<Void, Never>]()

    private var gameOriginal: CodingWorkspace?
    private var gameStageDirectory: URL?
    private var gameVerified = false
    private var gameNeeds3D: Bool {
        authoring.requires3D
    }
    private func gameInstructions() throws -> String {
        guard let file = Bundle.main.resourceURL?.appendingPathComponent("native-game-sdk/references/project.md") else { throw LocalFailure("缺少游戏工作区说明") }
        return try String(contentsOf:file,encoding:.utf8)
    }
    private func gameResponse(_ history:[[String:Any]], context:[String:Any], project:CodingWorkspace, repairFormat:Bool,
                              infer:(String) async throws -> String) async throws -> String {
        status?("使用 Three.js 游戏项目工作区")
        let catalog = try Self.catalog()
        var recent = Array(history.suffix(16))
        for i in recent.indices {
            if var blocks = recent[i]["content"] as? [[String:Any]] {
                for j in blocks.indices {
                    if var args = blocks[j]["arguments"] as? [String:Any] {
                        if let text = args["content"] as? String { args["content"] = String(text.prefix(300)) + " [完整源码已写入项目，可用 read_file 查看]" }
                        if args["base64"] != nil { args["base64"] = "[资源内容省略]" }
                        blocks[j]["arguments"] = args
                    }
                }
                recent[i]["content"] = blocks
            }
        }
        let input: [String:Any] = ["messages":recent,"tools":context["tools"] ?? []]
        let transcript = String(decoding:try JSONSerialization.data(withJSONObject:input,options:.sortedKeys),as:UTF8.self)
        let prompt = """
        Create or edit the browser JavaScript game project requested below. The host is a native SwiftUI app; this game's viewport runs HTML/CSS/ES modules with offline Three.js. Organize files and gameplay freely. Use normal browser and Three.js APIs. Preserve existing user data and unrelated working features on edits.
        Return ONLY one JSON object: {"tool":"write_file","arguments":{"path":"src/main.js","content":"..."}} or any available tool, or {"answer":"简短中文说明"}. Use actual tools to read and write project files. You may create folders/modules/assets, edit and delete files. An answer is accepted after run_game succeeds following the last change. Use its errors to iterate. Do not stop after creating a plan or a placeholder. Keep index.html as the entry. Do not claim rendering succeeded without a successful run_game result.
        \(repairFormat ? "Your previous response was not valid tool JSON. Return exactly one JSON object with a tool name and arguments, or an answer. Escape newlines inside JSON strings." : "")
        USER REQUEST:
        \(authoring.latest)
        \(authoring.prompt)
        Implement the requested gameplay, replacing unrelated starter/demo gameplay when needed. run_game must include a script that exercises the user's requested behaviors and returns {passed:true,...evidence}; rendering alone does not verify the game type or rules. Completion must summarize only behavior actually implemented and checked.
        GAME SKILL:
        \(catalog.skill(.game).instructions)
        \(try gameInstructions())
        PROJECT FILES:
        \(project.projectFiles.joined(separator:"\n"))
        RECENT TOOL CONTEXT:
        \(transcript)
        """
        var response = try await infer(prompt)
        if let end = response.range(of:"</think>") { response = String(response[end.upperBound...]) }
        response = response.trimmingCharacters(in:.whitespacesAndNewlines)
        if response.hasPrefix("```"), let newline = response.firstIndex(of:"\n") {
            response = String(response[response.index(after:newline)...]).components(separatedBy:"```")[0]
        }
        if let data = response.data(using:.utf8), let object = try? JSONSerialization.jsonObject(with:data) as? [String:Any],
           object["answer"] != nil && !gameVerified { return #"{"tool":"run_game","arguments":{}}"# }
        return response
    }

    func run(question: String, workspace: CodingWorkspace, conversationRequests: [String]? = nil, stop: StopSignal,
             status: @escaping (String) -> Void,
             onWrite: @escaping () -> Void,
             infer: @escaping (String) async throws -> String) async throws -> String {
        self.onWrite = onWrite
        let saved = (try? Data(contentsOf: workspace.state)).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [[String: Any]] ?? []
        authoring = AuthoringContext(question: question, conversationRequests: conversationRequests, savedMessages: saved)
        self.workspace = workspace
        if (try? workspace.app().game) == true {
            let folder = FileManager.default.temporaryDirectory.appendingPathComponent("game-work-" + UUID().uuidString)
            do { self.workspace = try workspace.stageGame(in:folder) }
            catch { try? FileManager.default.removeItem(at:folder);throw error }
            gameStageDirectory = folder
            gameOriginal = workspace
        }
        self.infer = infer; self.status = status; self.stop = stop
        gameVerified = false
        sdkSections = []; apiSkill = .app; readSkills = []; wrote = false; firstIcon = nil; rejectedSource = nil
        context.exceptionHandler = { [weak self] _, exception in
            self?.complete(.failure(LocalFailure(exception?.toString() ?? "pi 运行失败")))
        }
        let request: @convention(block) (String) -> Void = { [weak self] json in
            guard let self else { return }
            let id = UUID()
            self.requests[id] = Task { @MainActor [weak self] in
                await self?.handle(json)
                self?.requests[id] = nil
            }
        }
        context.setObject(request, forKeyedSubscript: "nativeRequest" as NSString)
        guard let url = Bundle.main.url(forResource: "PiAgent", withExtension: "js") else { throw LocalFailure("缺少 pi 运行时") }
        context.evaluateScript(try String(contentsOf: url, encoding: .utf8))
        if let exception = context.exception { throw LocalFailure(exception.toString()) }
        return try await withCheckedThrowingContinuation { continuation in
            finish = continuation
            context.objectForKeyedSubscript("PiNative").invokeMethod("run", withArguments: [question, saved, (try? workspace.app().game) == true])
        }
    }
    func cancel() {
        stop?.stop()
        complete(.failure(CancellationError()))
    }
    private func complete(_ result: Result<String, Error>) {
        guard let continuation = finish else { return }
        finish = nil; infer = nil; status = nil
        for request in requests.values { request.cancel() }
        requests.removeAll()
        if let folder = gameStageDirectory { try? FileManager.default.removeItem(at:folder) }
        gameStageDirectory = nil; gameOriginal = nil; workspace = nil
        continuation.resume(with: result)
    }
    // Load the same skill used by Codex from the signed app bundle.
    // Only page authoring goes through this adapter, never ordinary chat.
    private static let apiSkills = Result { try APISkillCatalog.bundled() }
    private static func catalog() throws -> APISkillCatalog { try apiSkills.get() }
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
        let attempts = messages.dropFirst(start).filter { $0["role"] as? String == "toolResult" && !["read_sdk","read_skill"].contains($0["toolName"] as? String ?? "") }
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
        let catalog = try Self.catalog()
        if readSkills.isEmpty { apiSkill = catalog.select(question:question,source:source) }
        if readSkills.insert(apiSkill).inserted { status?("载入" + apiSkill.title + "技能") }
        let sdk = catalog.document(apiSkill)
        if apiSkill == .game { sdkSections.insert("game") }
        sdkSections.formUnion(sdk.selected(for:question + "\n" + source + "\n" + issue))
        status?("读取 SDK · " + sdk.sections.filter { sdkSections.contains($0.id) }.map(\.id).joined(separator:", "))
        let prompt = """
        Write ONLY complete plain JavaScript for the native iPhone app requested by the user. This is a custom JavaScriptCore runtime, NOT React or React Native. All SDK functions are already globals. No HTML, DOM, imports, exports, JSX, React, hooks or explanation.
        USER REQUEST:
        \(question)
        \(authoring.prompt)
        \(NativeScript.requiresLiveInput(question) ? "必须实时更新：输入变化后立即显示结果，不能要求点击按钮。State 只保存原始输入，在 render() 内根据输入计算显示值。不要为派生结果设置一个只由按钮更新的 State。" : "")
        \(NativeScript.requiresManualSave(question) ? "如有草稿与保存：输入控件修改草稿，只有保存事件才更新独立的已保存 State。编辑草稿不得覆盖已保存内容。" : "")
        Implement the requested functionality and labels. SDK documentation describes available components, not an app to copy. For edits, preserve unrelated working features and existing State keys. User requests take priority over reference material.
        Available API skills:
        \(catalog.index)
        [API Skill \(apiSkill.rawValue)]
        \(catalog.skill(apiSkill).instructions)
        SDK chapter index:
        \(sdk.index)
        Included SDK chapters:
        \(sdk.read(sdkSections))
        To switch API skill, return ONLY {"tool":"read_skill","arguments":{"name":"native-game-sdk"}} or native-app-sdk. A skill introduces a workflow, not additional unimplemented APIs. If another API chapter is needed, return ONLY {"tool":"read_sdk","arguments":{"sections":["chapterID"]}} to load it before writing code. Request only missing chapters from the index. Otherwise output complete main.js. Never invent an API.
        \(apiSkill == .game ? "这是旧版原生小游戏，继续使用 main.js 和上面的原生 SDK。游戏技能中的浏览器项目说明仅用于 web-game 项目，此处不迁移运行时。" : "")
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
           let call = try? JSONSerialization.jsonObject(with:data) as? [String:Any], ["read_sdk","read_skill"].contains(call["tool"] as? String ?? "") {
            return code
        }
        if source.isEmpty {
            let line = code.prefix { !$0.isNewline }
            firstIcon = try IconDesign.parse(line) ?? .automatic(for: project.app(), hint: question)
            if line.hasPrefix("// @icon ") { code = String(code.dropFirst(line.count)) }
        }
        code = code.replacingOccurrences(of: #"(?m)^// @api-skill native-(?:app|game)-sdk\s*\n?"#, with:"", options:.regularExpression)
        code = "// @api-skill " + apiSkill.rawValue + "\n" + code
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
                if (try? workspace.app().game) == true {
                    reply = ["value":try await gameResponse(history,context:ctx,project:workspace,repairFormat:payload["repair"] as? Bool == true,infer:infer)]
                    break
                }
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
                if UIApplication.shared.applicationState != .active { status?("等待返回前台继续项目操作") }
                while UIApplication.shared.applicationState != .active {
                    try stop?.check()
                    try await Task.sleep(for: .milliseconds(200))
                }
                try stop?.check()
                let name = payload["name"] as? String ?? ""
                let args = payload["args"] as? [String: Any] ?? [:]
                if (try? workspace.app().game) == true {
                    if name == "read_skill" {
                        guard args["name"] as? String == "native-game-sdk" else { throw LocalFailure("游戏项目使用 native-game-sdk 技能") }
                        reply = ["value":try Self.catalog().skill(.game).instructions + "\n" + gameInstructions()]
                        break
                    }
                    if name == "read_file", let path = args["path"] as? String, path.hasPrefix("engine/") {
                        let file = try GameHost.engineFile(String(path.dropFirst(7)))
                        let lines = try String(contentsOf:file,encoding:.utf8).components(separatedBy:"\n")
                        let start = max(1,args["startLine"] as? Int ?? 1)
                        let count = min(1000,max(1,args["lineCount"] as? Int ?? 300))
                        reply = ["value":String(lines.dropFirst(start-1).prefix(count).joined(separator:"\n").prefix(48000))]
                        break
                    }
                    if name == "run_game" {
                        gameVerified = false
                        guard let script = args["script"] as? String, !script.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                            throw LocalFailure("请通过 run_game.script 检查用户要求的玩法或规则，并返回 {passed:true,...检查证据}；仅渲染成功不代表需求已完成。")
                        }
                        status?("检查游戏模块、脚本与渲染")
                        let result = try await GameVerifier.check(workspace,require3D:gameNeeds3D,script:script)
                        guard (result["checks"] as? [String: Any])?["passed"] as? Bool == true else {
                            throw LocalFailure("自检必须返回 {passed:true,...检查证据}，并验证当前用户要求的玩法；没有明确通过的自检结果不能发布。")
                        }
                        gameVerified = true
                        status?("游戏运行检查通过")
                        reply = ["value":String(decoding:try JSONSerialization.data(withJSONObject:result,options:.sortedKeys),as:UTF8.self)]
                        break
                    }
                    if name == "read_sdk" { throw LocalFailure("游戏项目的浏览器与 Three.js 用法见 read_skill native-game-sdk") }
                }
                if name == "read_skill", (try? workspace.app().native) == true {
                    guard let id = args["name"] as? String, let selected = APISkillCatalog.Kind(rawValue:id),
                          !readSkills.contains(selected) else { throw LocalFailure("请选择尚未读取的 API skill") }
                    let catalog = try Self.catalog()
                    apiSkill = selected
                    readSkills.insert(selected)
                    let sdk = catalog.document(selected)
                    sdkSections = sdkSections.intersection(Set(sdk.sections.map(\.id)))
                    if selected == .game { sdkSections.insert("game") }
                    status?("载入" + selected.title + "技能")
                    reply = ["value":"已加载 API skill：" + selected.rawValue]
                    break
                }
                if name == "read_sdk", (try? workspace.app().native) == true {
                    let sdk = try Self.catalog().document(apiSkill)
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
                        _ = try await NativeScript.validateGenerated(code, project: workspace, request: authoring.latest)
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
                let modifiesFile = ["write_file","edit_file","write_asset","delete_file"].contains(name)
                if modifiesFile { gameVerified = false; status?("写入 " + file) }
                reply = ["value": try workspace.execute(name, args: args)]
                wrote = true
                if modifiesFile {
                    status?("已保存 " + file)
                    if gameOriginal == nil { onWrite?() }
                }
            case "status": reply = ["value": true]
            case "done":
                let messages = payload["messages"] as? [[String:Any]] ?? []
                let last = messages.last { $0["role"] as? String == "assistant" }
                if let error = last?["errorMessage"] as? String { throw LocalFailure(error) }
                if (try? workspace.app().game) == true && !gameVerified { throw LocalFailure("游戏还未通过运行检查，请继续修复") }
                let destination = gameOriginal ?? workspace
                if let original = gameOriginal {
                    try original.publishGame(from:workspace)
                    status?("游戏项目检查通过并已发布")
                    onWrite?()
                }
                try JSONSerialization.data(withJSONObject:messages).write(to:destination.state,options:[.atomic,.completeFileProtection])
                let blocks = last?["content"] as? [[String: Any]] ?? []
                let text = blocks.compactMap { $0["text"] as? String }.joined(separator: "\n")
                complete(.success(text.isEmpty ? "本轮已结束，可在项目中查看已保存的文件。" : text))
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
        guard finish != nil else { return }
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
