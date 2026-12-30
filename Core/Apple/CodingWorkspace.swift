import Foundation

struct CodingWorkspace {
    let root: URL
    init(id: UUID, base: URL = URL.applicationSupportDirectory.appendingPathComponent("Conversations")) throws {
        let workspaceDirectory = base.appendingPathComponent(id.uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: workspaceDirectory.appendingPathComponent("files", isDirectory: true), withIntermediateDirectories: true)
        // Device container and temporary URLs may use different /var aliases.
        // Keep enumeration and containment checks on the same physical path.
        root = workspaceDirectory.resolvingSymlinksInPath()
        var directory = root
        var values = URLResourceValues(); values.isExcludedFromBackup = true
        try directory.setResourceValues(values)
    }
    var files: URL { root.appendingPathComponent("files", isDirectory: true) }
    var state: URL { root.appendingPathComponent("agent.json") }
    var htmlFiles: [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: files, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension.lowercased() == "html" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
    var isGame: Bool {
        guard let data = try? Data(contentsOf:root.appendingPathComponent("app.json")),
              let item = try? JSONDecoder().decode(MiniApp.self,from:data) else { return false }
        return item.game
    }
    var projectFiles: [String] {
        guard let scan = FileManager.default.enumerator(atPath:files.path) else { return [] }
        var result = [String]()
        for case let path as String in scan {
            let url = files.appendingPathComponent(path)
            if (try? url.resourceValues(forKeys:[.isSymbolicLinkKey]).isSymbolicLink) == true { continue }
            if (try? url.resourceValues(forKeys:[.isRegularFileKey]).isRegularFile) == true {
                result.append(path)
            }
        }
        return result.sorted()
    }
    func file(_ name: String) throws -> URL {
        if isGame {
            let parts = name.split(separator:"/",omittingEmptySubsequences:false)
            guard !name.isEmpty, name.utf8.count <= 1024, !name.contains("\\"),
                  !name.unicodeScalars.contains(where:{$0.value < 32}),
                  parts.allSatisfy({!$0.isEmpty && $0 != "." && $0 != ".."}), parts.first != "engine" else {
                throw failure("请使用游戏项目内的相对路径，engine 为只读引擎目录")
            }
            let url = files.appendingPathComponent(name)
            guard url.resolvingSymlinksInPath().path.hasPrefix(files.resolvingSymlinksInPath().path + "/") else { throw failure("文件超出游戏项目") }
            var current = files
            for part in parts {
                current.appendPathComponent(String(part))
                guard (try? FileManager.default.destinationOfSymbolicLink(atPath:current.path)) == nil else { throw failure("不支持符号链接") }
            }
            return url
        }
        guard !name.isEmpty, name.utf8.count < 100, name == (name as NSString).lastPathComponent,
              name == "main.js" || name.range(of: #"^[A-Za-z0-9_-]+\.html$"#, options: .regularExpression) != nil else {
            throw NSError(domain: "Coding", code: 1, userInfo: [NSLocalizedDescriptionKey: "仅支持 main.js 或项目内的 HTML 文件"])
        }
        let url = files.appendingPathComponent(name)
        guard (try? FileManager.default.destinationOfSymbolicLink(atPath: url.path)) == nil else { throw failure("不支持符号链接") }
        let resolved = url.resolvingSymlinksInPath().standardizedFileURL
        guard resolved.deletingLastPathComponent() == files.resolvingSymlinksInPath().standardizedFileURL else {
            throw NSError(domain: "Coding", code: 2, userInfo: [NSLocalizedDescriptionKey: "文件超出当前对话目录"])
        }
        return url
    }
    func execute(_ name: String, args: [String: Any]) throws -> String {
        if isGame { return try executeGame(name,args:args) }
        if (try? app().native) == true {
            if name == "list_files" { return FileManager.default.fileExists(atPath: try file("main.js").path) ? "main.js" : "" }
            guard args["path"] as? String == "main.js" else { throw failure("原生应用只支持 main.js") }
        } else if args["path"] as? String == "main.js" { throw failure("请先创建原生应用") }
        if name == "list_files" { return htmlFiles.map(\.lastPathComponent).joined(separator: "\n") }
        let url = try file(args["path"] as? String ?? "")
        if name == "read_file" {
            let text = try String(contentsOf: url, encoding: .utf8)
            guard text.utf8.count <= 24_000 else { throw failure("文件过长，请减少页面大小后继续") }
            return text
        }
        var content: String
        switch name {
        case "write_file":
            guard let text = args["content"] as? String, !text.isEmpty else { throw failure("源码不能为空") }
            content = text
        case "edit_file":
            guard let old = args["oldText"] as? String, !old.isEmpty, let new = args["newText"] as? String else { throw failure("缺少替换内容") }
            let original = try String(contentsOf: url, encoding: .utf8)
            guard original.components(separatedBy: old).count == 2 else { throw failure("待替换文字必须唯一匹配，请重新读取文件") }
            content = original.replacingOccurrences(of: old, with: new)
        default: throw failure("不支持的工具")
        }
        guard content.utf8.count <= 24_000 else { throw failure("首版每个文件最多 24 KB") }
        guard url.pathExtension == "js" || htmlFiles.count < 32 || FileManager.default.fileExists(atPath: url.path) else { throw failure("每个对话最多 32 个页面") }
        guard !content.isEmpty else { throw failure("源码不能为空") }
        try checkpoint(url, replacing: content)
        #if os(iOS)
        try Data(content.utf8).write(to: url, options: [.atomic, .completeFileProtection])
        #else
        try Data(content.utf8).write(to: url, options: .atomic)
        #endif
        return "已保存 \(url.lastPathComponent)，\(content.utf8.count) bytes"
    }
    private func executeGame(_ name: String, args: [String:Any]) throws -> String {
        if name == "list_files" { return projectFiles.joined(separator:"\n") }
        let path = args["path"] as? String ?? ""
        let url = try file(path)
        if name == "read_file" {
            let text = try String(contentsOf:url,encoding:.utf8)
            let lines = text.components(separatedBy:"\n")
            let start = max(1,args["startLine"] as? Int ?? 1)
            let count = min(1000,max(1,args["lineCount"] as? Int ?? 300))
            let selected = lines.dropFirst(start-1).prefix(count).joined(separator:"\n")
            return String(selected.prefix(48000)) + (lines.count > start-1+count || selected.count > 48000 ? "\n[还有内容，请使用 startLine 和 lineCount 继续读取]" : "")
        }
        if name == "delete_file" {
            guard FileManager.default.fileExists(atPath:url.path) else { throw failure("文件不存在") }
            let old = try Data(contentsOf:url)
            let folder = versions.appendingPathComponent(path)
            try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true)
            try old.write(to:folder.appendingPathComponent("\(Int64(Date().timeIntervalSince1970*1_000_000)).\(url.pathExtension)"),options:.atomic)
            try FileManager.default.removeItem(at:url)
            var item = try app();item.updated = Date();try item.save(in:self)
            return "已移除 " + path
        }
        let bytes: Data
        if name == "write_asset" {
            guard let base64 = args["base64"] as? String, let data = Data(base64Encoded:base64) else { throw failure("资源必须提供 base64 内容") }
            bytes = data
        } else {
            let content: String
            switch name {
            case "write_file":
                guard let text = args["content"] as? String else { throw failure("缺少文件内容") }
                content = text
            case "edit_file":
                guard let old = args["oldText"] as? String, !old.isEmpty, let new = args["newText"] as? String else { throw failure("缺少替换内容") }
                let original = try String(contentsOf:url,encoding:.utf8)
                guard original.components(separatedBy:old).count == 2 else { throw failure("待替换文字必须唯一匹配") }
                content = original.replacingOccurrences(of:old,with:new)
            default: throw failure("不支持的项目工具")
            }
            bytes = Data(content.utf8)
        }
        guard bytes.count <= 32_000_000 else { throw failure("单个游戏资源超过 32 MB") }
        let total = projectFiles.filter{$0 != path}.reduce(0) { sum, name in
            sum + ((try? file(name).resourceValues(forKeys:[.fileSizeKey]).fileSize) ?? 0)
        }
        guard total + bytes.count <= 256_000_000 else { throw failure("游戏项目超过 256 MB") }
        try FileManager.default.createDirectory(at:url.deletingLastPathComponent(),withIntermediateDirectories:true)
        if let old = try? Data(contentsOf:url), old != bytes {
            let folder = versions.appendingPathComponent(path)
            try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true)
            try old.write(to:folder.appendingPathComponent("\(Int64(Date().timeIntervalSince1970*1_000_000)).\(url.pathExtension)"),options:.atomic)
        }
        try bytes.write(to:url,options:.atomic)
        var item = try app();item.updated = Date();try item.save(in:self)
        return "已保存 " + path + "，\(bytes.count) bytes"
    }
    private func failure(_ text: String) -> NSError {
        NSError(domain: "Coding", code: 3, userInfo: [NSLocalizedDescriptionKey: text])
    }
}

struct IconDesign: Codable {
    let symbol: String
    let palette: String
}

struct MiniApp: Identifiable, Codable {
    let id: UUID
    var name: String
    var icon: String
    var entry: String = "main.js"
    var native: Bool { !game && entry == "main.js" }
    var runtime: String? = nil
    var game: Bool { runtime == "web-game" }
    var updated = Date()
    var suggestedIcon: IconDesign?
    var customIcon: Bool?
    var summary: String?

    func save(in project: CodingWorkspace) throws {
        try JSONEncoder().encode(self).write(to: project.manifest, options: .atomic)
    }
}

extension CodingWorkspace {
    static var library: URL { URL.applicationSupportDirectory.appendingPathComponent("Conversations") }
    var manifest: URL { root.appendingPathComponent("app.json") }
    var versions: URL { root.appendingPathComponent("versions") }
    var storage: URL { root.appendingPathComponent("storage.json") }

    // A manifest can exist before the first successful generation. Keep those
    // projects resumable without presenting them as runnable applications.
    func hasSource(for item: MiniApp) -> Bool {
        guard let url = try? file(item.entry),
              let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              values.isRegularFile == true else { return false }
        return (values.fileSize ?? 0) > 0
    }

    func app() throws -> MiniApp {
        let value = try JSONDecoder().decode(MiniApp.self, from: Data(contentsOf: manifest))
        guard value.id.uuidString == root.lastPathComponent else { throw failure("应用标识不匹配") }
        _ = try file(value.entry)
        return value
    }

    func snapshots(for name: String) throws -> [URL] {
        _ = try file(name)
        let folder = versions.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: folder.path) else { return [] }
        return try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == (name as NSString).pathExtension }.sorted { $0.lastPathComponent > $1.lastPathComponent }
    }

    private func checkpoint(_ url: URL, replacing content: String) throws {
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        let old = try Data(contentsOf: url)
        guard old != Data(content.utf8) else { return }
        let folder = versions.appendingPathComponent(url.lastPathComponent)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let stamp = Int64(Date().timeIntervalSince1970 * 1_000_000)
        try old.write(to: folder.appendingPathComponent("\(stamp).\(url.pathExtension)"), options: .atomic)
        for extra in try snapshots(for: url.lastPathComponent).dropFirst(30) {
            try? FileManager.default.removeItem(at: extra)
        }
    }

    func saveSource(_ source: String, name: String) throws {
        guard isGame || !source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw failure("源码不能为空") }
        _ = try execute("write_file", args: ["path": name, "content": source])
        // A manual change invalidates old tool results, but keeps the visible chat.
        if FileManager.default.fileExists(atPath: state.path) { try FileManager.default.removeItem(at: state) }
    }

    func storedValues() throws -> [String:String] {
        guard FileManager.default.fileExists(atPath: storage.path) else { return [:] }
        return try JSONDecoder().decode([String:String].self, from: Data(contentsOf: storage))
    }

    func changeStorage(_ action: String, key: String, value: String?) throws {
        var items = try storedValues()
        switch action {
        case "set":
            guard let value else { throw failure("缺少数据") }
            items[key] = value
        case "remove": items.removeValue(forKey: key)
        case "clear": items.removeAll()
        default: throw failure("未知存储操作")
        }
        try writeStorage(items)
    }

    func saveRuntime(state: String, collections: String) throws {
        var items = try storedValues()
        items["state"] = state
        items["collections"] = collections
        try writeStorage(items)
    }

    private func writeStorage(_ items: [String:String]) throws {
        let data = try JSONEncoder().encode(items)
        guard data.count <= 2_000_000 else { throw failure("这个应用的本地数据已超过 2 MB") }
        #if os(iOS)
        try data.write(to: storage, options: [.atomic, .completeFileProtection])
        #else
        try data.write(to: storage, options: [.atomic])
        #endif
    }
}

extension CodingWorkspace {
    func stageGame(in base: URL) throws -> CodingWorkspace {
        guard isGame, let id = UUID(uuidString:root.lastPathComponent) else { throw failure("不是游戏项目") }
        let stage = try CodingWorkspace(id:id,base:base)
        try app().save(in:stage)
        for path in projectFiles {
            let target = try stage.file(path)
            try FileManager.default.createDirectory(at:target.deletingLastPathComponent(),withIntermediateDirectories:true)
            try FileManager.default.copyItem(at:file(path),to:target)
        }
        if FileManager.default.fileExists(atPath:storage.path) { try FileManager.default.copyItem(at:storage,to:stage.storage) }
        return stage
    }
    func publishGame(from stage: CodingWorkspace) throws {
        guard isGame, stage.isGame, root.lastPathComponent == stage.root.lastPathComponent else { throw failure("游戏项目不匹配") }
        let fm = FileManager.default
        let incoming = root.appendingPathComponent("incoming-" + UUID().uuidString)
        let history = versions.appendingPathComponent("projects/" + String(Int64(Date().timeIntervalSince1970*1_000_000)))
        try fm.createDirectory(at:history,withIntermediateDirectories:true)
        try fm.copyItem(at:stage.files,to:incoming)
        let previous = history.appendingPathComponent("files")
        do {
            try fm.moveItem(at:files,to:previous)
            do { try fm.moveItem(at:incoming,to:files) }
            catch { try fm.moveItem(at:previous,to:files);throw error }
        } catch { try? fm.removeItem(at:incoming);throw error }
        // Retain per-file revisions as well as the complete previous project.
        if let scan = fm.enumerator(atPath:stage.versions.path) {
            for case let path as String in scan {
                let source = stage.versions.appendingPathComponent(path)
                guard (try? source.resourceValues(forKeys:[.isRegularFileKey]).isRegularFile) == true else { continue }
                let target = versions.appendingPathComponent(path)
                try fm.createDirectory(at:target.deletingLastPathComponent(),withIntermediateDirectories:true)
                if !fm.fileExists(atPath:target.path) { try fm.copyItem(at:source,to:target) }
            }
        }
        var manifest = try app();manifest.updated = Date();try manifest.save(in:self)
    }
}
