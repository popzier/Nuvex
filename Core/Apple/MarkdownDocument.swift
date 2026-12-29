import Foundation

struct MarkdownBlock: Identifiable {
    let id: Int
    var text: AttributedString
    var heading: Int?
    var code = false
    var language: String?
    var quoteDepth = 0
    var marker: String?
    var listDepth = 0
    var table: Int?
    var row = 0
    var column = 0
    var headerCell = false
}

struct MarkdownSection: Identifiable {
    var blocks: [MarkdownBlock]
    var id: Int { blocks[0].id }
    var isTable: Bool { blocks[0].table != nil }
}

struct MarkdownDocument {
    let sections: [MarkdownSection]
    var blocks: [MarkdownBlock] { sections.flatMap(\.blocks) }

    init(_ source: String) {
        guard let parsed = try? AttributedString(markdown: source) else {
            sections = [MarkdownSection(blocks: [MarkdownBlock(id: 0, text: AttributedString(source))])]
            return
        }
        var blocks = [MarkdownBlock]()
        for run in parsed.runs {
            let components = run.presentationIntent?.components ?? []
            let id = components.first?.identity ?? 0
            var text = AttributedString(parsed[run.range])
            text.presentationIntent = nil
            if blocks.last?.id == id {
                blocks[blocks.count - 1].text.append(text)
                continue
            }
            var block = MarkdownBlock(id: id, text: text)
            for (index, component) in components.enumerated() {
                switch component.kind {
                case .header(let level): block.heading = level
                case .codeBlock(let hint): block.code = true; block.language = hint
                case .blockQuote: block.quoteDepth += 1
                case .listItem(let ordinal):
                    block.listDepth += 1
                    if block.marker == nil, index + 1 < components.count {
                        block.marker = components[index + 1].kind == .orderedList ? "\(ordinal)." : "•"
                    }
                case .table: block.table = component.identity
                case .tableHeaderRow: block.headerCell = true
                case .tableRow(let row): block.row = row
                case .tableCell(let column): block.column = column
                default: break
                }
            }
            blocks.append(block)
        }
        var result = [MarkdownSection]()
        for block in blocks {
            if let table = block.table, result.last?.blocks.first?.table == table {
                result[result.count - 1].blocks.append(block)
            } else {
                result.append(MarkdownSection(blocks: [block]))
            }
        }
        sections = result
    }
}
