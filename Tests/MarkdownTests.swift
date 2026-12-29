import Foundation

@main struct MarkdownTests {
    static func main() {
        let document = MarkdownDocument("# 标题\n\n**粗体**、*斜体*、`inline` 和 [链接](https://example.com)\n\n- 第一项\n  - 子项\n\n3. 第三项\n4. 第四项\n\n> 引用\n\n```swift\nlet value = 1\n    print(value)\n```\n\n| 名称 | 值 |\n| --- | --- |\n| A | 1 |")
        let blocks = document.blocks
        precondition(blocks.first?.heading == 1)
        precondition(blocks.contains { $0.marker == "•" && $0.listDepth == 2 })
        precondition(blocks.contains { $0.marker == "3." })
        precondition(blocks.contains { $0.quoteDepth == 1 })
        let paragraph = blocks.first { String($0.text.characters).contains("inline") }!
        precondition(paragraph.text.runs.contains { $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true })
        precondition(paragraph.text.runs.contains { $0.inlinePresentationIntent?.contains(.emphasized) == true })
        precondition(paragraph.text.runs.contains { $0.link?.absoluteString == "https://example.com" })
        let code = blocks.first { $0.code }!
        precondition(code.language == "swift")
        precondition(String(code.text.characters) == "let value = 1\n    print(value)\n")
        let table = document.sections.first { $0.isTable }!
        precondition(table.blocks.count == 4)
        precondition(table.blocks.filter(\.headerCell).count == 2)
        precondition(table.blocks.last?.row == 1 && table.blocks.last?.column == 1)
        for text in ["", "普通文本", "```swift\nlet partial =", "**尚未结束", "中文\n\n第二段"] {
            let parsed = MarkdownDocument(text)
            if !text.isEmpty { precondition(!parsed.blocks.isEmpty) }
        }
        precondition(MarkdownDocument("第一段\n\n第二段").sections.count == 2)
        print("Markdown tests passed: headings, inline formatting, links, nested lists, quotes, code, tables and partial streaming output.")
    }
}
