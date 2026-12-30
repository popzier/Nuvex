import SwiftUI
import UIKit

struct MarkdownMessage: View {
    private let document: MarkdownDocument

    init(_ source: String) { document = MarkdownDocument(source) }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach(document.sections) { section in
                if section.isTable { table(section.blocks) }
                else if let block = section.blocks.first {
                    if block.code { MarkdownCodeBlock(block: block) }
                    else { paragraph(block) }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .textSelection(.enabled)
        .tint(Color.conversationLink)
    }

    private func inline(_ source: AttributedString) -> AttributedString {
        var styled = source
        for run in source.runs where run.inlinePresentationIntent?.contains(.code) == true {
            styled[run.range].font = .system(.body, design: .monospaced)
        }
        return styled
    }

    private func paragraph(_ block: MarkdownBlock) -> some View {
        HStack(alignment: .top, spacing: 10) {
            if block.quoteDepth > 0 {
                RoundedRectangle(cornerRadius: 2).fill(.secondary.opacity(0.4)).frame(width: 3)
            }
            if let marker = block.marker {
                Text(marker).monospacedDigit().frame(minWidth: 20, alignment: .trailing)
            }
            Text(inline(block.text))
                .font(block.heading.map { $0 == 1 ? .title2.bold() : $0 == 2 ? .title3.bold() : .headline } ?? .body)
                .lineSpacing(5)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityAddTraits(block.heading == nil ? [] : .isHeader)
        }
        .padding(.leading, CGFloat(max(0, block.listDepth - 1)) * 20)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func table(_ blocks: [MarkdownBlock]) -> some View {
        let rows = Array(Set(blocks.map(\.row))).sorted()
        let columns = (blocks.map(\.column).max() ?? 0) + 1
        return ScrollView(.horizontal) {
            Grid(alignment: .topLeading, horizontalSpacing: 0, verticalSpacing: 0) {
                ForEach(rows, id: \.self) { row in
                    GridRow(alignment: .top) {
                        ForEach(0..<columns, id: \.self) { column in
                            let cell = blocks.first { $0.row == row && $0.column == column }
                            Text(inline(cell?.text ?? AttributedString("")))
                                .fontWeight(cell?.headerCell == true ? .semibold : .regular)
                                .frame(minWidth: 100, maxWidth: 240, alignment: .leading)
                                .fixedSize(horizontal: false, vertical: true)
                                .padding(10)
                                .frame(maxHeight: .infinity, alignment: .topLeading)
                                .background(row == 0 ? Color.primary.opacity(0.07) : Color.clear)
                                .overlay(Rectangle().stroke(Color.secondary.opacity(0.2), lineWidth: 0.5))
                        }
                    }
                }
            }
            .padding(1)
        }
    }
}

private struct MarkdownCodeBlock: View {
    let block: MarkdownBlock
    @State private var copied = false
    private var code: String { String(block.text.characters) }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(block.language.flatMap { $0.isEmpty ? nil : $0 } ?? "代码")
                    .font(.caption.monospaced()).foregroundStyle(.secondary)
                Spacer(minLength: 12)
                Button {
                    UIPasteboard.general.setItems([["public.utf8-plain-text": code]], options: [.localOnly: true])
                    copied = true
                    Task { try? await Task.sleep(for: .seconds(1.5)); copied = false }
                } label: {
                    Label(copied ? "已复制" : "复制", systemImage: copied ? "checkmark" : "doc.on.doc")
                        .font(.caption).frame(minHeight: 44)
                }.buttonStyle(.plain).accessibilityLabel("复制代码")
            }.padding(.horizontal, 12)
            Divider()
            ScrollView(.horizontal) {
                Text(code).font(.system(.footnote, design: .monospaced))
                    .textSelection(.enabled).fixedSize(horizontal: true, vertical: true)
                    .padding(12)
            }
        }
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.secondary.opacity(0.2), lineWidth: 1))
    }
}
