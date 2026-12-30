import Foundation
struct LocalFailure: LocalizedError {
    let errorDescription: String?
    init(_ text:String) { errorDescription = text }
}
@main struct SDKDocumentTests {
    static func main() throws {
        let text = try String(contentsOfFile:"Apps/iOS/AgentSkills/native-app-sdk/references/api.md",encoding:.utf8)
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
        let root = "Apps/iOS/AgentSkills/"
        let catalog = try APISkillCatalog(
            appSkill:String(contentsOfFile:root + "native-app-sdk/SKILL.md",encoding:.utf8), appAPI:text,
            gameSkill:String(contentsOfFile:root + "native-game-sdk/SKILL.md",encoding:.utf8),
            gameAPI:String(contentsOfFile:root + "native-game-sdk/references/gameplay.md",encoding:.utf8))
        precondition(catalog.select(question:"做一个喝水打卡应用",source:"") == .app)
        precondition(catalog.select(question:"做一个井字棋小游戏",source:"") == .game)
        precondition(catalog.select(question:"调整重新开始按钮",source:"// @api-skill native-game-sdk") == .game)
        precondition(!catalog.document(.app).sections.contains(where:{$0.id == "game"}))
        precondition(catalog.document(.game).expanded(["gametime"]).isSuperset(of:["game","timer","core"]))
        precondition(!catalog.document(.game).read(["game"]).contains("HTTP.get"))
        precondition(catalog.skill(.app).instructions.contains("read_sdk"))
        precondition(catalog.skill(.game).instructions.contains("Three.js"))
        print("PASS API skills, app/game routing, persisted game selection, shared references")
        print("PASS SDK chapter selection, dependencies, deduplication, existing-code lookup, smaller context")
        print("Simple task documentation bytes \(sdk.read(simple).utf8.count) / full \(text.utf8.count)")
    }
}
