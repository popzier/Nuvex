import Foundation
@main struct GameWorkspaceTests {
    static func main() throws {
        let base = URL(fileURLWithPath:FileManager.default.currentDirectoryPath).appendingPathComponent(".build/game-workspace-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:base) }
        let id = UUID(), project = try CodingWorkspace(id:UUID(),base:base)
        try MiniApp(id:UUID(uuidString:project.root.lastPathComponent)!,name:"Game",icon:"",entry:"index.html",runtime:"web-game").save(in:project)
        _ = try project.execute("write_file",args:["path":"index.html","content":"<script type=module src='./src/main.js'></script>"])
        _ = try project.execute("write_file",args:["path":"src/main.js","content":"export const score=1;\nconsole.log(score)"])
        precondition(project.projectFiles == ["index.html","src/main.js"])
        for path in ["../escape.js","/tmp/game.js","src/../../escape.js","src//main.js","engine/build/three.module.js","src\\main.js"] {
            do { _ = try project.file(path);fatalError("Invalid path accepted") } catch {}
        }
        let other = try CodingWorkspace(id:id,base:base)
        try FileManager.default.createSymbolicLink(at:project.files.appendingPathComponent("escape"),withDestinationURL:other.files)
        do { _ = try project.file("escape/test.js");fatalError("Symlink accepted") } catch {}
        _ = try project.execute("write_asset",args:["path":"assets/test.bin","base64":Data([0,1,255]).base64EncodedString()])
        precondition(try! Data(contentsOf:project.file("assets/test.bin")) == Data([0,1,255]))
        try project.changeStorage("set",key:"best",value:"12")
        let stage = try project.stageGame(in:base.appendingPathComponent("stage"))
        let alias = base.appendingPathComponent("stage-alias")
        try FileManager.default.createSymbolicLink(at:alias,withDestinationURL:base.appendingPathComponent("stage"))
        let aliased = try CodingWorkspace(id:UUID(uuidString:project.root.lastPathComponent)!,base:alias)
        precondition(aliased.root == stage.root)
        precondition(aliased.projectFiles == stage.projectFiles)
        _ = try aliased.execute("write_file",args:["path":"deep/new/module.js","content":"export const aliasWorks=true"])
        precondition(stage.projectFiles.contains("deep/new/module.js"))
        _ = try stage.execute("edit_file",args:["path":"src/main.js","oldText":"score=1","newText":"score=2"])
        _ = try stage.execute("delete_file",args:["path":"assets/test.bin"])
        precondition(try! project.execute("read_file",args:["path":"src/main.js"]).contains("score=1"))
        try project.publishGame(from:stage)
        precondition(try! project.execute("read_file",args:["path":"src/main.js"]).contains("score=2"))
        precondition(!project.projectFiles.contains("assets/test.bin"))
        precondition(try! project.storedValues()["best"] == "12")
        precondition(try! !project.snapshots(for:"src/main.js").isEmpty)
        print("PASS game folders, modules, assets, boundary checks, staged editing, publication, storage and revisions")
    }
}
