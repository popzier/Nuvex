import Foundation

struct CodingWorkspace {
    let root: URL
    init(id: UUID, base: URL = URL.applicationSupportDirectory.appendingPathComponent("Conversations")) throws {
        root = base.appendingPathComponent(id.uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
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
    func file(_ name: String) throws -> URL {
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
    var native: Bool { entry == "main.js" }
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
            .filter { $0.pathExtension == (name == "main.js" ? "js" : "html") }.sorted { $0.lastPathComponent > $1.lastPathComponent }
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
        guard !source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw failure("源码不能为空") }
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
