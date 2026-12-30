import SwiftUI
import UIKit

@MainActor final class CodeEditorState: ObservableObject {
    @Published var line = 1
    @Published var column = 1
    @Published var lines = 1
    @Published var canUndo = false
    @Published var canRedo = false
    @Published var focused = false
    weak var editor: UITextView?
    var synchronize: (() -> Void)?

    func undo() { editor?.undoManager?.undo(); synchronize?() }
    func redo() { editor?.undoManager?.redo(); synchronize?() }
    func find() {
        guard let find = editor?.findInteraction else { return }
        if find.isFindNavigatorVisible { find.dismissFindNavigator() }
        else { find.presentFindNavigator(showingReplace: true) }
    }
    func dismissKeyboard() { editor?.resignFirstResponder() }
}

enum CodeLanguage {
    static func label(_ path: String) -> String {
        switch (path as NSString).pathExtension.lowercased() {
        case "js", "mjs", "jsx": return "JavaScript"
        case "ts", "tsx": return "TypeScript"
        case "html": return "HTML"
        case "css": return "CSS"
        case "json", "gltf": return "JSON"
        case "glsl", "vert", "frag": return "GLSL"
        case "wgsl": return "WGSL"
        case "svg": return "SVG"
        case "md": return "Markdown"
        default: return "Text"
        }
    }
}

struct SourceEditor: UIViewRepresentable {
    @Binding var text: String
    let path: String
    let state: CodeEditorState
    var fontSize: CGFloat = 14
    var lineNumbers = true
    var wrapsLines = true

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIView(context: Context) -> CodeEditorCanvas {
        let canvas = CodeEditorCanvas()
        canvas.editor.delegate = context.coordinator
        canvas.editor.accessibilityLabel = "应用源代码"
        canvas.editor.accessibilityIdentifier = "studio.source"
        context.coordinator.canvas = canvas
        canvas.appearanceChanged = { [weak coordinator = context.coordinator] in coordinator?.highlight() }
        state.editor = canvas.editor
        state.synchronize = { [weak coordinator = context.coordinator] in coordinator?.changed() }
        canvas.editor.inputAccessoryView = context.coordinator.accessory()
        return canvas
    }

    func updateUIView(_ canvas: CodeEditorCanvas, context: Context) {
        let coordinator = context.coordinator
        coordinator.parent = self
        canvas.editor.isEditable = context.environment.isEnabled
        canvas.configure(fontSize: fontSize, numbers: lineNumbers, wraps: wrapsLines)
        if canvas.editor.text != text, canvas.editor.markedTextRange == nil {
            canvas.editor.text = text
            canvas.editor.undoManager?.removeAllActions()
            coordinator.highlight()
        } else if coordinator.highlightedSize != fontSize || coordinator.highlightedPath != path {
            coordinator.highlight()
        }
        coordinator.refresh()
    }

    static func dismantleUIView(_ canvas: CodeEditorCanvas, coordinator: Coordinator) {
        coordinator.pending?.cancel()
        canvas.editor.findInteraction?.dismissFindNavigator()
        canvas.editor.resignFirstResponder()
        canvas.editor.delegate = nil
    }

    @MainActor final class Coordinator: NSObject, UITextViewDelegate {
        var parent: SourceEditor
        weak var canvas: CodeEditorCanvas?
        var pending: DispatchWorkItem?
        var highlightedSize: CGFloat = 0
        var highlightedPath = ""
        private var inserting = false

        init(_ parent: SourceEditor) { self.parent = parent }

        func changed() {
            guard let editor = canvas?.editor else { return }
            parent.text = editor.text
            canvas?.rebuildLines()
            refresh()
            pending?.cancel()
            let work = DispatchWorkItem { [weak self] in self?.highlight() }
            pending = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.12, execute: work)
        }

        func textViewDidChange(_ textView: UITextView) { changed() }
        func textViewDidChangeSelection(_ textView: UITextView) { refresh() }
        func textViewDidBeginEditing(_ textView: UITextView) { refresh() }
        func textViewDidEndEditing(_ textView: UITextView) { highlight(); refresh() }
        func scrollViewDidScroll(_ scrollView: UIScrollView) { canvas?.gutter.setNeedsDisplay() }

        func textView(_ textView: UITextView, shouldChangeTextIn range: NSRange, replacementText text: String) -> Bool {
            guard !inserting, text == "\n", range.length == 0, textView.markedTextRange == nil else { return true }
            let source = textView.text as NSString
            let row = source.lineRange(for: NSRange(location: range.location, length: 0))
            let prefix = source.substring(with: NSRange(location: row.location, length: range.location - row.location))
            var indent = String(prefix.prefix { $0 == " " || $0 == "\t" })
            if let last = prefix.last(where: { !$0.isWhitespace }), "{[(".contains(last) { indent += "  " }
            guard !indent.isEmpty else { return true }
            inserting = true
            textView.insertText("\n" + indent)
            inserting = false
            return false
        }

        func refresh() {
            guard let canvas else { return }
            let editor = canvas.editor
            let offset = min(editor.selectedRange.location, (editor.text as NSString).length)
            let row = canvas.lineIndex(at: offset)
            let start = canvas.lineStarts[row]
            let column = (editor.text as NSString).substring(with: NSRange(location: start, length: offset - start)).count + 1
            let count = canvas.lineStarts.count
            let undo = editor.undoManager?.canUndo ?? false, redo = editor.undoManager?.canRedo ?? false
            let focused = editor.isFirstResponder
            let state = parent.state
            DispatchQueue.main.async { [weak state] in
                guard let state, state.editor === editor else { return }
                if state.line != row + 1 { state.line = row + 1 }
                if state.column != column { state.column = column }
                if state.lines != count { state.lines = count }
                if state.canUndo != undo { state.canUndo = undo }
                if state.canRedo != redo { state.canRedo = redo }
                if state.focused != focused { state.focused = focused }
            }
            canvas.gutter.setNeedsDisplay()
        }

        func highlight() {
            guard let canvas, canvas.editor.markedTextRange == nil else { return }
            highlightedSize = parent.fontSize; highlightedPath = parent.path
            CodeSyntax.apply(to: canvas.editor, path: parent.path, size: parent.fontSize)
            canvas.rebuildLines()
        }

        func accessory() -> UIToolbar {
            let toolbar = UIToolbar(frame: CGRect(x: 0, y: 0, width: 390, height: 44))
            toolbar.autoresizingMask = [.flexibleWidth]
            toolbar.tintColor = .label
            var items = [UIBarButtonItem]()
            for (title, value) in [("⇥", "  "), ("{ }", "{}"), ("( )", "()"), ("[ ]", "[]"), (";", ";"), ("\"", "\"")] {
                let item = UIBarButtonItem(title: title, style: .plain, target: nil, action: nil)
                item.primaryAction = UIAction(title: title) { [weak self] _ in
                    guard let editor = self?.canvas?.editor, editor.isEditable else { return }
                    let selected = editor.selectedRange
                    if value.count == 2, value != "  " {
                        let inner = (editor.text as NSString).substring(with: selected)
                        editor.insertText(String(value.prefix(1)) + inner + String(value.suffix(1)))
                        editor.selectedRange = NSRange(location: selected.location + 1, length: (inner as NSString).length)
                    } else { editor.insertText(value) }
                    self?.refresh()
                }
                item.accessibilityLabel = value == "  " ? "缩进两个空格" : "插入 " + value
                items.append(item)
            }
            items.append(UIBarButtonItem(systemItem: .flexibleSpace))
            let dismiss = UIBarButtonItem(image: UIImage(systemName: "keyboard.chevron.compact.down"), style: .plain, target: nil, action: nil)
            dismiss.accessibilityLabel = "收起键盘"
            dismiss.primaryAction = UIAction(title: "收起键盘", image: UIImage(systemName: "keyboard.chevron.compact.down")) { [weak self] _ in self?.canvas?.editor.resignFirstResponder() }
            items.append(dismiss)
            toolbar.items = items
            return toolbar
        }
    }
}

@MainActor final class CodeEditorCanvas: UIView {
    let editor = UITextView(usingTextLayoutManager: false)
    let gutter = CodeLineGutter()
    var lineStarts = [0]
    private var configuredSize: CGFloat = 0
    private var showsNumbers = true
    private var wraps = true
    var appearanceChanged: (() -> Void)?

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .secondarySystemGroupedBackground
        editor.backgroundColor = .clear
        editor.autocapitalizationType = .none
        editor.autocorrectionType = .no
        editor.smartQuotesType = .no
        editor.smartDashesType = .no
        editor.smartInsertDeleteType = .no
        editor.spellCheckingType = .no
        editor.keyboardDismissMode = .interactive
        editor.isFindInteractionEnabled = true
        editor.alwaysBounceVertical = true
        editor.textContainer.lineFragmentPadding = 0
        editor.adjustsFontForContentSizeCategory = false
        gutter.canvas = self
        gutter.isAccessibilityElement = false
        gutter.isUserInteractionEnabled = false
        addSubview(editor); addSubview(gutter)
        registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (canvas: CodeEditorCanvas, _: UITraitCollection) in
            canvas.appearanceChanged?()
            canvas.gutter.setNeedsDisplay()
        }
    }
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    func configure(fontSize: CGFloat, numbers: Bool, wraps: Bool) {
        guard configuredSize != fontSize || showsNumbers != numbers || self.wraps != wraps else { return }
        let previouslyWrapped = self.wraps
        configuredSize = fontSize; showsNumbers = numbers; self.wraps = wraps
        editor.font = .monospacedSystemFont(ofSize: fontSize, weight: .regular)
        gutter.isHidden = !numbers
        editor.textContainer.widthTracksTextView = wraps
        if wraps && !previouslyWrapped { editor.contentOffset.x = 0 }
        setNeedsLayout()
    }

    func rebuildLines() {
        lineStarts = [0]
        let string = editor.text as NSString
        for index in 0..<string.length where string.character(at: index) == 10 { lineStarts.append(index + 1) }
        setNeedsLayout(); gutter.setNeedsDisplay()
    }

    func lineIndex(at offset: Int) -> Int {
        var low = 0, high = lineStarts.count
        while low < high {
            let middle = (low + high) / 2
            if lineStarts[middle] <= offset { low = middle + 1 } else { high = middle }
        }
        return max(0, low - 1)
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let digits = max(3, String(lineStarts.count).count)
        let width: CGFloat = showsNumbers ? CGFloat(digits) * max(8, configuredSize * 0.62) + 20 : 0
        editor.frame = bounds
        gutter.frame = CGRect(x: 0, y: 0, width: width, height: bounds.height)
        let inset = UIEdgeInsets(top: 14, left: width + 12, bottom: 24, right: 16)
        if editor.textContainerInset != inset { editor.textContainerInset = inset }
        if !wraps {
            editor.textContainer.size = CGSize(width: 1_000_000, height: CGFloat.greatestFiniteMagnitude)
            editor.contentSize.width = max(bounds.width, ceil(editor.layoutManager.usedRect(for: editor.textContainer).maxX) + inset.left + inset.right)
        }
        else { editor.textContainer.size.width = max(1, bounds.width - inset.left - inset.right) }
        gutter.setNeedsDisplay()
    }

}

@MainActor final class CodeLineGutter: UIView {
    weak var canvas: CodeEditorCanvas?
    override func draw(_ rect: CGRect) {
        guard let canvas, let font = canvas.editor.font else { return }
        UIColor.tertiarySystemGroupedBackground.setFill(); UIRectFill(bounds)
        UIColor.separator.withAlphaComponent(0.3).setFill()
        UIRectFill(CGRect(x: bounds.width - 0.5, y: 0, width: 0.5, height: bounds.height))
        let editor = canvas.editor, manager = editor.layoutManager
        let visible = CGRect(x: 0, y: max(0, editor.contentOffset.y - editor.textContainerInset.top), width: editor.bounds.width, height: editor.bounds.height)
        let glyphs = manager.glyphRange(forBoundingRect: visible, in: editor.textContainer)
        let chars = manager.characterRange(forGlyphRange: glyphs, actualGlyphRange: nil)
        let start = canvas.lineIndex(at: chars.location)
        let selected = canvas.lineIndex(at: min(editor.selectedRange.location, (editor.text as NSString).length))
        let paragraph = NSMutableParagraphStyle(); paragraph.alignment = .right
        let numberFont = UIFont.monospacedDigitSystemFont(ofSize: max(10, font.pointSize - 2), weight: .regular)
        for index in start..<canvas.lineStarts.count {
            let position = canvas.lineStarts[index]
            let y: CGFloat
            if position < (editor.text as NSString).length {
                let glyph = manager.glyphIndexForCharacter(at: position)
                y = manager.lineFragmentRect(forGlyphAt: glyph, effectiveRange: nil).minY
            } else { y = manager.extraLineFragmentRect.minY }
            let top = y + editor.textContainerInset.top - editor.contentOffset.y
            if top > bounds.height { break }
            let color = selected == index ? UIColor.secondaryLabel : UIColor.tertiaryLabel
            (String(index + 1) as NSString).draw(in: CGRect(x: 4, y: top + 2, width: bounds.width - 14, height: font.lineHeight + 5),
                withAttributes: [.font: numberFont, .foregroundColor: color, .paragraphStyle: paragraph])
        }
    }
}

private enum CodeSyntax {
    private struct Rule {
        let regex: NSRegularExpression
        let color: UIColor
        init(_ pattern: String, _ color: UIColor) { regex = try! NSRegularExpression(pattern: pattern); self.color = color }
    }
    private static let rules = [
        Rule(#"\b(?:const|let|var|function|return|if|else|for|while|do|switch|case|break|continue|new|class|extends|import|export|from|async|await|throw|try|catch|finally|typeof|instanceof|void|this|true|false|null|undefined|in|of|default|static|interface|type|public|private)\b"#, .systemPurple),
        Rule(#"\b\d+(?:\.\d+)?\b"#, .systemOrange),
        Rule(#"\b[A-Za-z_$][\w$]*(?=\s*\()"#, .systemBlue),
        Rule(#"</?[A-Za-z][A-Za-z0-9:.-]*|/?>"#, .systemTeal),
        Rule(#"(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)"#, .systemBrown),
        Rule(#"//[^\n]*|/\*[\s\S]*?\*/|<!--[\s\S]*?-->"#, .secondaryLabel)
    ]
    private static let tokens = try! NSRegularExpression(pattern: rules.enumerated()
        .map { "(?<token\($0.offset)>\($0.element.regex.pattern))" }.joined(separator: "|"))

    static func apply(to editor: UITextView, path: String, size: CGFloat) {
        let text = editor.text ?? ""
        let full = NSRange(location: 0, length: (text as NSString).length)
        let paragraph = NSMutableParagraphStyle(); paragraph.lineSpacing = 4
        let base: [NSAttributedString.Key: Any] = [.font: UIFont.monospacedSystemFont(ofSize: size, weight: .regular),
            .foregroundColor: UIColor.label, .paragraphStyle: paragraph]
        let undo = editor.undoManager
        let wasRegistering = undo?.isUndoRegistrationEnabled == true
        if wasRegistering { undo?.disableUndoRegistration() }
        editor.textStorage.beginEditing()
        editor.textStorage.addAttributes(base, range: full)
        if CodeLanguage.label(path) != "Text", text.utf8.count <= 300_000 {
            for match in tokens.matches(in: text, range: full) {
                for index in rules.indices where match.range(withName: "token\(index)").location != NSNotFound {
                    editor.textStorage.addAttribute(.foregroundColor, value: rules[index].color, range: match.range)
                    break
                }
            }
        }
        editor.textStorage.endEditing()
        editor.typingAttributes = base
        if wasRegistering { undo?.enableUndoRegistration() }
    }
}
