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
