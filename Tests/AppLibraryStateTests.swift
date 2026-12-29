import Foundation

@main
struct AppLibraryStateTests {
    static func main() throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("library-state-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: base) }

        // Old manifests have neither a summary nor a draft flag. They must
        // remain readable without rewriting their identity, entry or icon.
        let id = UUID()
        let old: [String: Any] = ["id": id.uuidString, "name": "旧计数器", "icon": "🔢", "entry": "main.js", "updated": 0]
        let item = try JSONDecoder().decode(MiniApp.self, from: JSONSerialization.data(withJSONObject: old))
        precondition(item.id == id && item.entry == "main.js" && item.summary == nil)
        let project = try CodingWorkspace(id: id, base: base)
        try item.save(in: project)
        precondition(!project.hasSource(for: item), "A new manifest must remain a draft")

        let file = try project.file(item.entry)
        try Data().write(to: file)
        precondition(!project.hasSource(for: item), "An empty file is not runnable")
        try project.saveSource("function render() { return Text('旧版本') }", name: item.entry)
        precondition(project.hasSource(for: item))
        try project.changeStorage("set", key: "count", value: "7")
        try project.saveSource("function render() { return Text('新版本') }", name: item.entry)
        let versions = try project.snapshots(for: item.entry)
        precondition(versions.count == 2, "Both prior source versions must be retained")
        let prior = try String(contentsOf: versions[0], encoding: .utf8)
        precondition(prior.contains("旧版本"))
        try project.saveSource(prior, name: item.entry)
        let stored = try project.storedValues()
        precondition(stored["count"] == "7", "Restoring code must preserve application data")

        var described = item
        described.summary = "记录每天喝了几杯水"
        try described.save(in: project)
        let restored = try project.app()
        precondition(restored.summary == described.summary && restored.id == item.id && restored.icon == item.icon)

        let linked = try CodingWorkspace(id: UUID(), base: base)
        let linkedItem = MiniApp(id: UUID(uuidString: linked.root.lastPathComponent)!, name: "链接", icon: "")
        try linkedItem.save(in: linked)
        try FileManager.default.createSymbolicLink(at: linked.files.appendingPathComponent("main.js"), withDestinationURL: file)
        precondition(!linked.hasSource(for: linkedItem), "Symlinks must not be classified as runnable source")

        let folder = try CodingWorkspace(id: UUID(), base: base)
        let folderItem = MiniApp(id: UUID(uuidString: folder.root.lastPathComponent)!, name: "目录", icon: "")
        try FileManager.default.createDirectory(at: folder.files.appendingPathComponent("main.js"), withIntermediateDirectories: true)
        precondition(!folder.hasSource(for: folderItem), "A directory is not runnable source")
        print("PASS: legacy manifests, draft classification, source readiness, summary round-trip, version restore, data preservation, symlink and directory handling")
    }
}
