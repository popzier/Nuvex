import SwiftUI

private enum StudioExit { case library, preview }

struct AppStudio: View {
    @EnvironmentObject private var chat: LocalChat
    @Environment(\.dismiss) private var dismiss
    let app: MiniApp
    private let initialPrompt: String?
    @State private var currentItem: MiniApp?
    @State private var mode: StudioMode
    @State private var playedFromEditor = false
    @State private var source = ""
    @State private var original = ""
    @State private var snapshots = [URL]()
    @State private var saving = false
    @State private var panel: Panel?
    @State private var revision = UUID()
    @StateObject private var session = AppSession()
    @State private var pendingExit: StudioExit?
    @State private var clear = false
    @State private var loaded = false
    @State private var showingServices = false
    @State private var showingChanges = false
    @State private var showingVersions = false
    @State private var renaming = false
    @State private var name = ""
    @State private var icon = ""
    @FocusState private var typing: Bool

    init(route: StudioRoute) {
        app = route.item
        initialPrompt = route.prompt
        _mode = State(initialValue: route.mode)
    }

    private var item: MiniApp { currentItem ?? app }
    private var dirty: Bool { source != original }
    private var inConversation: Bool { mode == .chat || (mode == .preview && loaded && original.isEmpty) }
    private var subpage: Bool { mode != .code && !inConversation && session.depth > 1 }
    private var running: Bool { mode == .run }
    private var returningToConversation: Bool { running && playedFromEditor }
    private var backLabel: String {
        if returningToConversation { return "返回对话" }
        if mode == .code { return "返回预览" }
        if subpage && session.error == nil { return "返回上一页" }
        return "应用库"
    }
    private var busy: Bool { chat.phase != nil || saving }
    private var project: CodingWorkspace? { try? CodingWorkspace(id: app.id) }
    private var lastIssue: String? {
        guard chat.phase == nil, let last = chat.conversation.messages.last,
              last.answer.isEmpty, !last.note.isEmpty else { return nil }
        return last.note
    }

    private func read() {
        do {
            let project = try CodingWorkspace(id: app.id)
            currentItem = try project.app()
            let url = try project.file(app.entry)
            original = FileManager.default.fileExists(atPath: url.path) ? try String(contentsOf: url, encoding: .utf8) : ""
            source = original
            snapshots = try project.snapshots(for: app.entry)
            revision = UUID()
        } catch { chat.error = error.localizedDescription }
    }

    private func save(_ code: String) {
        guard let project, !busy else { return }
        typing = false
        saving = true
        Task {
            defer { saving = false }
            do {
                guard code.utf8.count <= 24_000 else { throw LocalFailure("单个文件最多 24 KB") }
                if app.native { _ = try await NativeScript.validate(code, project: project) }
                if original.isEmpty, app.native, var saved = try? project.app(), !saved.usesCustomIcon {
                    saved.suggestedIcon = .automatic(for: saved, hint: code)
                    try saved.save(in: project)
                }
                try project.saveSource(code, name: app.entry)
                read()
                mode = .preview
            } catch { chat.error = "未保存，原版本已保留。" + error.localizedDescription }
        }
    }

    private func leave(_ destination: StudioExit) {
        guard !busy else { return }
        typing = false
        if dirty { pendingExit = destination }
        else { finishExit(destination) }
    }

    private func finishExit(_ destination: StudioExit) {
        switch destination {
        case .library: dismiss()
        case .preview: source = original; mode = .preview
        }
    }

    private func openCode() {
        source = original
        if source.isEmpty, app.native { source = "function render() {\n  return Text('你好，Nuvex')\n}" }
        mode = .code
    }

    private var studioContent: some View {
        Group {
            if mode == .code { editor }
            else if inConversation { StudioConversation(isNew: original.isEmpty) }
            else { canvas.frame(maxWidth: .infinity, maxHeight: .infinity) }
        }
        .background(Color(uiColor: .systemGroupedBackground).ignoresSafeArea())
        .navigationTitle(mode == .code ? "编辑代码" : (subpage ? session.page : item.name))
        .navigationBarTitleDisplayMode(.inline)
    }

    @ToolbarContentBuilder
    private var studioToolbar: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            Button {
                if returningToConversation {
                    typing = false
                    playedFromEditor = false
                    mode = .chat
                } else if subpage && session.error == nil { session.send(-3) }
                else { leave(mode == .code ? .preview : .library) }
            } label: {
                Image(systemName: "chevron.left").frame(minWidth: 44, minHeight: 44)
            }.accessibilityLabel(backLabel)
                .accessibilityIdentifier("studio.back")
                .disabled(busy || (!returningToConversation && subpage && session.waiting && session.error == nil))
        }
        ToolbarItemGroup(placement: .topBarTrailing) {
            if !running {
                Button { typing = false; playedFromEditor = true; mode = .run; chat.releaseResources() } label: {
                    Image(systemName: "play.fill").frame(minWidth: 44, minHeight: 44)
                }.disabled(original.isEmpty || busy || dirty)
                    .accessibilityLabel("运行应用").accessibilityIdentifier("studio.run")
                moreMenu.disabled(busy || dirty)
            }
        }
    }

    private var studioNavigation: some View {
        NavigationStack {
            studioContent
                .toolbar { studioToolbar }
                .safeAreaInset(edge: .bottom, spacing: 0) {
                    if mode == .preview && !inConversation && loaded { editingStatus }
                }
        }
        .tint(.nuvex)
        .onAppear {
            guard !loaded else { return }
            loaded = true
            read()
            if mode == .code { openCode() }
            else if original.isEmpty { mode = .chat }
            if let prompt = initialPrompt, !prompt.isEmpty, !chat.busy {
                chat.draft = prompt
                chat.send()
            }
        }
        .onChange(of: chat.sourceRevision) { _, _ in
            guard !inConversation, !dirty, chat.conversation.id == app.id else { return }
            read()
            mode = .preview
        }
        .onChange(of: chat.phase) { before, after in
            guard before != nil, after == nil, chat.conversation.id == app.id, !dirty else { return }
            read()
            if !original.isEmpty, lastIssue == nil {
                mode = .preview
                showingChanges = false
            }
        }
    }

    private var studioSheets: some View {
        studioNavigation
            .sheet(isPresented:$showingServices) {
                NavigationStack { AppServicesEditor(app:item).toolbar { Button("完成") { showingServices = false } } }
            }
            .sheet(isPresented: $showingChanges) {
                NavigationStack {
                    StudioConversation(isNew: false)
                        .navigationTitle("修改 " + item.name).navigationBarTitleDisplayMode(.inline)
                        .toolbar { ToolbarItem(placement: .confirmationAction) {
                            Button("完成") { showingChanges = false }
                        } }
                }
                .presentationDetents([.medium, .large]).presentationDragIndicator(.visible)
            }
            .sheet(isPresented: $showingVersions) {
                StudioVersionsView(snapshots: snapshots) { url in
                    do { save(try String(contentsOf: url, encoding: .utf8)) }
                    catch { chat.error = error.localizedDescription }
                }
            }
            .sheet(item: $panel) { selected in
                switch selected {
                case .models: ModelSheet()
                case .settings: SettingsSheet()
                default: HTMLProjectSheet()
                }
            }
    }

    var body: some View {
        studioSheets
            .alert("提示", isPresented: Binding(get: { !inConversation && panel == nil && !showingChanges && !showingVersions && chat.error != nil }, set: { if !$0 { chat.error = nil } })) {
                Button("好") { chat.error = nil }
            } message: { Text(chat.error ?? "") }
            .alert("放弃未保存的修改？", isPresented: Binding(get: { pendingExit != nil }, set: { if !$0 { pendingExit = nil } }), presenting: pendingExit) { destination in
                Button("继续编辑", role: .cancel) { pendingExit = nil }
                Button("放弃修改", role: .destructive) { pendingExit = nil; finishExit(destination) }
            }
            .alert("名称与图标", isPresented: $renaming) {
                TextField("应用名称", text: $name)
                TextField("自定义表情，留空自动生成", text: $icon)
                Button("取消", role: .cancel) { }
                Button("保存") { rename() }.disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .alert("清空创作对话？", isPresented: $clear) {
                Button("取消", role: .cancel) { }
                Button("清空", role: .destructive) {
                    if let index = chat.history.firstIndex(where: { $0.id == app.id }) {
                        chat.erase(IndexSet(integer: index))
                        chat.openApp(item)
                    }
                }
            } message: { Text("源码、版本和应用数据都会保留。") }
            .interactiveDismissDisabled(busy || dirty)
    }

    private var moreMenu: some View {
        Menu {
            if !inConversation {
                Button("描述修改", systemImage: "sparkles") { showingChanges = true }
                    .accessibilityIdentifier("studio.modify")
            }
            Button("名称与图标", systemImage: "app") {
                name = item.name; icon = item.usesCustomIcon ? item.icon : ""; renaming = true
            }
            Button("编辑代码", systemImage: "chevron.left.forwardslash.chevron.right", action: openCode)
            Button("版本记录（\(snapshots.count)）", systemImage: "clock.arrow.circlepath") { showingVersions = true }
                .disabled(snapshots.isEmpty)
            if !app.native { Button("所有 HTML 页面") { panel = .project } }
            Divider()
            Button("权限与网络鉴权",systemImage:"hand.raised") { showingServices = true }
            Button("模型与服务", systemImage: "cpu") { panel = .models }
            Button("重新加载", systemImage: "arrow.clockwise", action: read)
            Button("清空创作对话", role: .destructive) { clear = true }
        } label: {
            Image(systemName: "ellipsis").frame(minWidth: 44, minHeight: 44)
        }.accessibilityLabel("更多编辑操作").accessibilityIdentifier("studio.more")
    }

    private func rename() {
        guard let project else { return }
        do {
            var saved = try project.app()
            saved.name = String(name.trimmingCharacters(in: .whitespacesAndNewlines).prefix(30))
            let emoji = String(icon.trimmingCharacters(in: .whitespacesAndNewlines).prefix(1))
            if !emoji.isEmpty { saved.icon = emoji; saved.customIcon = true }
            else if saved.usesCustomIcon {
                saved.icon = ""; saved.customIcon = false
                if saved.suggestedIcon == nil { saved.suggestedIcon = .automatic(for: saved) }
            }
            try saved.save(in: project)
            currentItem = saved
        } catch { chat.error = error.localizedDescription }
    }

    @ViewBuilder private var canvas: some View {
        if !original.isEmpty, let project {
            if app.native { NativeCanvas(project: project, revision: revision, session: session) }
            else if let file = try? project.file(app.entry) {
                HTMLPreview(file: file, report: { chat.error = $0 }).id(revision)
            }
        }
    }

    @ViewBuilder private var editingStatus: some View {
        if let phase = chat.phase {
            VStack(spacing: 9) {
                HStack(spacing: 10) {
                    ProgressView()
                    Text(phase).font(.subheadline).lineLimit(2)
                    Spacer(minLength: 0)
                    Button("停止", systemImage: "stop.fill") { chat.stop() }
                        .frame(minHeight: 44).accessibilityIdentifier("studio.stop")
                }
                Button("查看创作记录") { showingChanges = true }.font(.footnote).frame(minHeight: 44)
            }.padding(12).modifier(StudioFloatingSurface())
                .padding(.horizontal, 16).padding(.bottom, 8)
        } else if let issue = lastIssue {
            Text(issue).font(.footnote).foregroundStyle(.secondary).lineLimit(3)
                .padding(.horizontal, 16).padding(.bottom, 8)
        }
    }

    private var editor: some View {
        VStack(spacing: 0) {
            HStack {
                Text(app.entry).font(.footnote.monospaced())
                Spacer()
                if dirty { Text("未保存").font(.caption).foregroundStyle(.secondary) }
            }.padding(16)
            SourceEditor(text: $source).padding(.horizontal, 8).disabled(busy)
                .accessibilityIdentifier("studio.source")
            HStack {
                Text("\(source.utf8.count) / 24000 字节").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                Spacer()
                Button("收起键盘") {
                    UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
                }.font(.footnote).frame(minHeight: 44)
            }.padding(.horizontal, 16)
            Button { save(source) } label: {
                Text(saving ? "检查中…" : "保存并预览").font(.headline).frame(maxWidth: .infinity, minHeight: 44)
            }.buttonStyle(.borderedProminent).controlSize(.large)
                .disabled(!dirty || busy || source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .accessibilityIdentifier("studio.save").padding(16)
        }
    }
}

private struct StudioConversation: View {
    @EnvironmentObject private var chat: LocalChat
    let isNew: Bool
    @State private var models = false
    @FocusState private var typing: Bool

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    if chat.conversation.messages.isEmpty {
                        Text(isNew ? "描述你希望这个应用做什么。" : "告诉我哪里需要调整，现有功能和数据会保留。")
                            .foregroundStyle(.secondary).padding(.vertical, 16)
                    }
                    ForEach(chat.conversation.messages) { message in
                        MessageBlock(message: message, progress: message.id == chat.conversation.messages.last?.id ? chat.phase : nil)
                    }
                    Color.clear.frame(height: 1).id("end")
                }.padding(18)
            }.modifier(ConversationKeyboardDismissal(focus: $typing))
                .onChange(of: chat.conversation.messages.last?.answer, initial: true) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
                .onChange(of: chat.conversation.messages.count) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
        }
        .background(Color(uiColor: .systemGroupedBackground).ignoresSafeArea())
        .safeAreaInset(edge: .bottom, spacing: 0) { composer }
        .onDisappear { typing = false }
        .sheet(isPresented: $models) { ModelSheet() }
        .alert("提示", isPresented: Binding(get: { !models && chat.error != nil }, set: { if !$0 { chat.error = nil } })) {
            Button("好") { chat.error = nil }
        } message: { Text(chat.error ?? "") }
    }

    private var composer: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                ModelDestinationRow { typing = false; models = true }
                Spacer(minLength: 0)
                if typing {
                    Button { typing = false } label: {
                        Image(systemName: "keyboard.chevron.compact.down").frame(width: 44, height: 44)
                    }.accessibilityLabel("收起键盘")
                }
            }.padding(.horizontal, 8)
            HStack(alignment: .bottom, spacing: 10) {
                TextField(isNew ? "描述应用功能" : "例如，把标题改成“每日喝水”", text: $chat.draft, axis: .vertical)
                    .lineLimit(1...5).focused($typing).padding(.vertical, 10)
                    .accessibilityLabel(isNew ? "描述需求" : "修改需求").accessibilityIdentifier("studio.change")
                Button {
                    if chat.phase != nil { chat.stop() }
                    else if chat.choice == .unselected { typing = false; models = true }
                    else { typing = false; chat.send() }
                } label: {
                    Image(systemName: chat.phase == nil ? "arrow.up" : "stop.fill")
                        .font(.headline).foregroundStyle(Color.nuvexContrast).frame(width: 44, height: 44)
                        .background(Color.nuvex, in: Circle())
                }.disabled(chat.phase == nil && (chat.busy || chat.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
                    .accessibilityLabel(chat.phase == nil ? (isNew ? "发送需求" : "发送修改") : "停止生成")
                    .accessibilityIdentifier("studio.send")
            }.padding(9).padding(.leading, 7).modifier(StudioFloatingSurface())
        }.padding(.horizontal, 14).padding(.bottom, 8)
    }
}

private struct StudioVersionsView: View {
    @Environment(\.dismiss) private var dismiss
    let snapshots: [URL]
    let restore: (URL) -> Void
    @State private var selected: URL?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(snapshots, id: \.self) { url in
                        let date = Date(timeIntervalSince1970: (Double(url.deletingPathExtension().lastPathComponent) ?? 0) / 1_000_000)
                        Button { selected = url } label: {
                            HStack {
                                Label(date.formatted(date: .abbreviated, time: .standard), systemImage: "clock.arrow.circlepath")
                                Spacer()
                                Image(systemName: "chevron.right").font(.caption).foregroundStyle(.secondary)
                            }.frame(minHeight: 44)
                        }
                    }
                } footer: { Text("恢复源码会归档当前版本，应用数据保持不变。") }
            }
            .navigationTitle("版本记录").navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("完成") { dismiss() } } }
            .alert("恢复此版本？", isPresented: Binding(get: { selected != nil }, set: { if !$0 { selected = nil } }), presenting: selected) { url in
                Button("取消", role: .cancel) { }
                Button("恢复代码") { restore(url); dismiss() }
            } message: { _ in Text("当前代码会自动归档，应用数据保持不变。") }
        }
    }
}

private struct SourceEditor: UIViewRepresentable {
    @Binding var text: String
    class Delegate: NSObject, UITextViewDelegate {
        var text: Binding<String>
        init(_ text: Binding<String>) { self.text = text }
        func textViewDidChange(_ textView: UITextView) { text.wrappedValue = textView.text }
    }
    func makeCoordinator() -> Delegate { Delegate($text) }
    func makeUIView(context: Context) -> UITextView {
        let editor = UITextView()
        editor.font = .monospacedSystemFont(ofSize: 14, weight: .regular)
        editor.adjustsFontForContentSizeCategory = true
        editor.autocapitalizationType = .none
        editor.autocorrectionType = .no
        editor.smartQuotesType = .no
        editor.smartDashesType = .no
        editor.smartInsertDeleteType = .no
        editor.spellCheckingType = .no
        editor.keyboardDismissMode = .onDrag
        editor.backgroundColor = .secondarySystemGroupedBackground
        editor.delegate = context.coordinator
        editor.accessibilityLabel = "应用源代码"
        return editor
    }
    func updateUIView(_ editor: UITextView, context: Context) {
        editor.isEditable = context.environment.isEnabled
        if editor.text != text && editor.markedTextRange == nil { editor.text = text }
    }
}
