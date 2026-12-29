import Foundation
import JavaScriptCore

@main struct CodingTests {
    static func main() throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: base) }
        let first = try CodingWorkspace(id: UUID(), base: base)
        let other = try CodingWorkspace(id: UUID(), base: base)
        _ = try first.execute("write_file", args: ["path": "index.html", "content": "<h1>First</h1>"])
        precondition(other.htmlFiles.isEmpty)
        for bad in ["../index.html", "/tmp/page.html", "agent.json", "a/b.html"] {
            do { _ = try first.file(bad); fatalError("accepted traversal") } catch {}
        }
        try FileManager.default.createSymbolicLink(at: first.files.appendingPathComponent("outside.html"), withDestinationURL: other.files.appendingPathComponent("page.html"))
        do { _ = try first.file("outside.html"); fatalError("accepted symlink") } catch {}
        do { _ = try first.execute("edit_file", args: ["path": "index.html", "oldText": "absent", "newText": "x"]); fatalError("accepted bad edit") } catch {}
        let js = JSContext()!
        var completed = false
        var rounds = 0
        var transcript = [[String: Any]]()
        js.exceptionHandler = { _, value in fatalError(value!.toString() + "\n" + (value?.objectForKeyedSubscript("stack").toString() ?? "")) }
        let handler: @convention(block) (String) -> Void = { request in
            let object = try! JSONSerialization.jsonObject(with: Data(request.utf8)) as! [String: Any]
            let id = object["id"] as! Int; let kind = object["kind"] as! String
            FileHandle.standardError.write(Data("bridge: \(kind)\n".utf8))
            let payload = object["payload"] as! [String: Any]
            var value: Any = true
            switch kind {
            case "infer":
                rounds += 1
                value = rounds == 1 ? #"{"tool":"edit_file","arguments":{"path":"index.html","oldText":"First","newText":"Updated"}}"# : #"{"answer":"页面已更新"}"#
            case "tool": value = try! first.execute(payload["name"] as! String, args: payload["args"] as! [String: Any])
            case "done": transcript = payload["messages"] as! [[String: Any]]; completed = true
            case "failed": fatalError(String(describing: payload))
            default: break
            }
            js.objectForKeyedSubscript("PiNative").invokeMethod("resolve", withArguments: [id, ["value": value]])
        }
        js.setObject(handler, forKeyedSubscript: "nativeRequest" as NSString)
        js.evaluateScript(try String(contentsOfFile: "Core/AgentRuntime/Generated/PiAgent.js", encoding: .utf8))
        js.objectForKeyedSubscript("PiNative").invokeMethod("run", withArguments: ["Update heading", []])
        let deadline = Date().addingTimeInterval(10)
        while !completed && Date() < deadline { RunLoop.current.run(until: Date().addingTimeInterval(0.01)) }
        precondition(completed && rounds == 2, "completed=\(completed) rounds=\(rounds)")
        precondition(transcript.contains { $0["role"] as? String == "toolResult" })
        precondition(try! String(contentsOf: first.file("index.html"), encoding: .utf8).contains("Updated"))
        print("PASS: embedded pi loop, native edit tool, transcript, folder isolation, traversal, symlinks and failed edit")
    }
}
