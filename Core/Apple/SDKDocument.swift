import Foundation

struct SDKDocument {
    struct Section {
        let id: String
        let dependencies, terms: [String]
        let body: String
    }
    let sections: [Section]
    init(_ text: String) throws {
        let pattern = #"<!-- sdk ([a-z]+) \|([^|]*)\|([^>]*)-->"#
        let regex = try NSRegularExpression(pattern:pattern)
        let matches = regex.matches(in:text,range:NSRange(text.startIndex...,in:text))
        sections = matches.enumerated().map { i, match in
            func group(_ n:Int) -> String { String(text[Range(match.range(at:n),in:text)!]).trimmingCharacters(in:.whitespacesAndNewlines) }
            let bodyStart = Range(match.range,in:text)!.upperBound
            let end = i+1 < matches.count ? Range(matches[i+1].range,in:text)!.lowerBound : text.endIndex
            return Section(id:group(1),dependencies:group(2).split(separator:" ").map(String.init),
                           terms:group(3).split(separator:" ").map(String.init),body:String(text[bodyStart..<end]).trimmingCharacters(in:.whitespacesAndNewlines))
        }
        guard sections.first?.id == "core", Set(sections.map(\.id)).count == sections.count,
              sections.allSatisfy({ s in s.dependencies.allSatisfy { d in sections.contains { $0.id == d } } }) else {
            throw LocalFailure("SDK 文档章节无效")
        }
    }
    var index: String { sections.map { "\($0.id): \($0.terms.joined(separator:" "))" }.joined(separator:"\n") }
    func selected(for text: String) -> Set<String> {
        var ids: Set<String> = ["core","design"]
        for section in sections where section.terms.contains(where:{term in
            if term.unicodeScalars.allSatisfy({ $0.isASCII }) {
                return text.range(of:"(?i)(?<![A-Za-z0-9_])" + NSRegularExpression.escapedPattern(for:term) + "(?![A-Za-z0-9_])",options:.regularExpression) != nil
            }
            return text.localizedCaseInsensitiveContains(term)
        }) {
            ids.insert(section.id)
        }
        return expanded(ids)
    }
    func expanded(_ ids: Set<String>) -> Set<String> {
        var result = ids
        while true {
            let before = result
            for section in sections where result.contains(section.id) { result.formUnion(section.dependencies) }
            if before == result { return result }
        }
    }
    func read(_ ids: Set<String>) -> String {
        sections.filter { expanded(ids).contains($0.id) }.map { "[SDK \($0.id)]\n" + $0.body }.joined(separator:"\n\n")
    }
}

struct APISkillCatalog {
    enum Kind: String, CaseIterable, Hashable {
        case app = "native-app-sdk"
        case game = "native-game-sdk"
        var title: String { self == .app ? "应用创作 API" : "游戏创作 API" }
    }
    struct Skill {
        let name, description, instructions: String
        init(_ text: String) throws {
            guard text.hasPrefix("---\n"),
                  let end = text.range(of:"\n---\n",range:text.index(text.startIndex,offsetBy:4)..<text.endIndex) else {
                throw LocalFailure("API skill 缺少 frontmatter")
            }
            let header = text[text.index(text.startIndex,offsetBy:4)..<end.lowerBound]
            func field(_ key:String) -> String? {
                header.split(separator:"\n").first(where:{$0.hasPrefix(key + ":")})?
                    .dropFirst(key.count+1).trimmingCharacters(in:.whitespacesAndNewlines)
            }
            guard let name = field("name"), !name.isEmpty, let description = field("description"), !description.isEmpty else {
                throw LocalFailure("API skill 需要 name 和 description")
            }
            self.name = name
            self.description = description
            instructions = String(text[end.upperBound...]).trimmingCharacters(in:.whitespacesAndNewlines)
        }
    }
    private let app, game: Skill
    private let appDocument, gameDocument: SDKDocument
    init(appSkill:String, appAPI:String, gameSkill:String, gameAPI:String) throws {
        app = try Skill(appSkill)
        game = try Skill(gameSkill)
        guard app.name == Kind.app.rawValue, game.name == Kind.game.rawValue else {
            throw LocalFailure("API skill 名称不匹配")
        }
        appDocument = try SDKDocument(appAPI)
        gameDocument = try SDKDocument(appAPI + "\n\n" + gameAPI)
    }
    func skill(_ kind: Kind) -> Skill { kind == .app ? app : game }
    func document(_ kind: Kind) -> SDKDocument { kind == .app ? appDocument : gameDocument }
    var index: String {
        Kind.allCases.map { let entry = skill($0); return entry.name + " — " + entry.description }.joined(separator:"\n")
    }
    func select(question:String, source:String) -> Kind {
        let gameWords = ["游戏","3d","三维","跑酷","赛车","弹球","井字棋","扫雷","翻牌","贪吃蛇","数独","2048","消消乐","俄罗斯方块","打地鼠","拼图","石头剪刀布","game"]
        if gameWords.contains(where:{question.localizedCaseInsensitiveContains($0)}) { return .game }
        if source.contains("// @api-skill " + Kind.game.rawValue) { return .game }
        return .app
    }
    static func bundled() throws -> APISkillCatalog {
        func read(_ skill:String,_ file:String) throws -> String {
            let path = skill + "/" + file
            guard let url = Bundle.main.resourceURL?.appendingPathComponent(path),
                  FileManager.default.fileExists(atPath:url.path) else { throw LocalFailure("缺少 API skill 资源：" + path) }
            return try String(contentsOf:url,encoding:.utf8)
        }
        return try APISkillCatalog(appSkill:read(Kind.app.rawValue,"SKILL.md"),
            appAPI:read(Kind.app.rawValue,"references/api.md"),
            gameSkill:read(Kind.game.rawValue,"SKILL.md"),
            gameAPI:read(Kind.game.rawValue,"references/gameplay.md"))
    }
}
