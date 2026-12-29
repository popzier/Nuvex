import Foundation
struct LocalFailure: LocalizedError {
    let errorDescription: String?
    init(_ text:String) { errorDescription = text }
}
@main struct SDKDocumentTests {
    static func main() throws {
        let text = try String(contentsOfFile:"Docs/NativeSDK.md",encoding:.utf8)
        let sdk = try SDKDocument(text)
        let simple = sdk.selected(for:"创建计数器 main.js")
        precondition(simple == ["core","design"])
        let nearby = sdk.selected(for:"搜索附近公园，拍照和定时提醒")
        precondition(nearby.isSuperset(of:["location","photo","timer","notification","async"]))
        let edit = sdk.selected(for:"修正标题\nconst s=Storage.query('logs'); Timer.setTimeout(()=>{},500)")
        precondition(edit.contains("storage") && edit.contains("timer") && !edit.contains("ai"))
        precondition(sdk.expanded(["photo"]) == ["photo","async"])
        let body = sdk.read(["photo","async"])
        precondition(body.components(separatedBy:"## 异步服务").count == 2)
        precondition(!body.contains("Storage.put"))
        precondition(sdk.read(simple).utf8.count < text.utf8.count / 2)
        do { _ = try SDKDocument("no chapters"); fatalError("Invalid document accepted") } catch {}
        print("PASS SDK chapter selection, dependencies, deduplication, existing-code lookup, smaller context")
        print("Simple task documentation bytes \(sdk.read(simple).utf8.count) / full \(text.utf8.count)")
    }
}
