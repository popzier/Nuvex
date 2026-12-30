import SwiftUI
import UniformTypeIdentifiers

private enum StudioExit { case library, preview }

struct AppStudio: View {
    @EnvironmentObject private var chat: LocalChat
    @Environment(\.dismiss) private var dismiss
    let app: MiniApp
    private let initialPrompt: String?
    @State private var currentItem: MiniApp?
    @State private var mode: StudioMode
    @State private var playedFromEditor = false
    @State private var importingGameAssets = false
    @State private var creatingGameFile = false
    @State private var newGameFile = ""
    @State private var gameIssue: String?
    @StateObject private var codeEditor = CodeEditorState()
    @State private var showingEditorFiles = false
    @State private var editorFileSearch = ""
    @AppStorage("codeEditorFontSize") private var codeFontSize = 14.0
    @AppStorage("codeEditorLineNumbers") private var codeLineNumbers = true
    @AppStorage("codeEditorWrapsLines") private var codeWrapsLines = true
    @State private var editingFile: String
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
        _editingFile = State(initialValue:route.item.entry)
    }

    private var item: MiniApp { currentItem ?? app }
    private var dirty: Bool { source != original }
    private var canSave: Bool { dirty && !busy && (app.game || !source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) }
    private var inConversation: Bool { mode == .chat || (mode == .preview && loaded && original.isEmpty && !app.game) }
    private var subpage: Bool { mode != .code && !inConversation && session.depth > 1 }
    private var running: Bool { mode == .run }
    private var fullscreenGame: Bool { app.game && running }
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
        gameIssue = nil
        do {
            let project = try CodingWorkspace(id: app.id)
            currentItem = try project.app()
            let url = try project.file(editingFile)
            original = FileManager.default.fileExists(atPath: url.path) ? try String(contentsOf: url, encoding: .utf8) : ""
            source = original
            snapshots = try project.snapshots(for: editingFile)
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
                guard app.game || code.utf8.count <= 24_000 else { throw LocalFailure("单个文件最多 24 KB") }
                if app.native { _ = try await NativeScript.validate(code, project: project) }
                if original.isEmpty, app.native, var saved = try? project.app(), !saved.usesCustomIcon {
                    saved.suggestedIcon = .automatic(for: saved, hint: code)
                    try saved.save(in: project)
                }
                try project.saveSource(code, name: editingFile)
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

    private func goBack() {
        if returningToConversation {
            typing = false
            playedFromEditor = false
            mode = .chat
        } else if subpage && session.error == nil { session.send(-3) }
        else { leave(mode == .code ? .preview : .library) }
    }

    private var studioContent: some View {
        Group {
            if mode == .code { editor }
            else if inConversation { StudioConversation(isNew: original.isEmpty) }
            else {
                canvas.frame(maxWidth: .infinity, maxHeight: .infinity)
                    .ignoresSafeArea(.container, edges: fullscreenGame ? .all : [])
            }
        }
        .background(Color.pageBackground.ignoresSafeArea())
        .overlay(alignment: .topTrailing) {
            if fullscreenGame {
                Button(action: goBack) {
                    Image(systemName: "xmark").font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(.primary)
                        .frame(width: 44, height: 44)
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .modifier(StudioFloatingSurface())
                .accessibilityLabel(backLabel)
                .accessibilityIdentifier("studio.back")
                .disabled(busy)
                .padding(12)
            }
        }
        .navigationTitle(mode == .code ? "编辑代码" : (subpage ? session.page : item.name))
        .navigationBarTitleDisplayMode(.inline)
    }

    @ToolbarContentBuilder
    private var studioToolbar: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            Button(action: goBack) {
                Image(systemName: "chevron.left").frame(minWidth: 44, minHeight: 44)
            }.accessibilityLabel(backLabel)
                .accessibilityIdentifier("studio.back")
                .disabled(busy || (!returningToConversation && subpage && session.waiting && session.error == nil))
        }
        ToolbarItemGroup(placement: .topBarTrailing) {
            if !running {
                Button { typing = false; playedFromEditor = true; mode = .run; chat.releaseResources() } label: {
                    Image(systemName: "play.fill").frame(minWidth: 44, minHeight: 44)
                }.disabled((!app.game && original.isEmpty) || busy || dirty)
                    .accessibilityLabel("运行应用").accessibilityIdentifier("studio.run")
                moreMenu.disabled(busy || dirty)
            }
        }
    }

    private var studioNavigation: some View {
        NavigationStack {
            studioContent
                .toolbar { studioToolbar }
                .toolbar(fullscreenGame ? .hidden : .visible, for: .navigationBar)
                .statusBarHidden(fullscreenGame)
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
            .sheet(isPresented: $showingEditorFiles) { editorFiles }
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
            .alert("新建游戏文件",isPresented:$creatingGameFile) {
            TextField("例如 src/player.js",text:$newGameFile).textInputAutocapitalization(.never).autocorrectionDisabled()
            Button("取消",role:.cancel) {}
            Button("创建") {
                do {
                    guard let project else { return }
                    let path = newGameFile.trimmingCharacters(in:.whitespacesAndNewlines)
                    guard !FileManager.default.fileExists(atPath:try project.file(path).path) else { throw LocalFailure("该文件已存在") }
                    _ = try project.execute("write_file",args:["path":path,"content":""])
                    editingFile = path;read();mode = .code
                } catch { chat.error = error.localizedDescription }
            }
        } message: { Text("可以使用目录路径，文件会保存在当前游戏项目中。") }
        .fileImporter(isPresented:$importingGameAssets,allowedContentTypes:[.item],allowsMultipleSelection:true) { result in
            do {
                guard let project else { return }
                for url in try result.get() {
                    let access = url.startAccessingSecurityScopedResource()
                    defer { if access { url.stopAccessingSecurityScopedResource() } }
                    let path = "assets/" + url.lastPathComponent
                    guard !FileManager.default.fileExists(atPath:try project.file(path).path) else { throw LocalFailure("同名资源已存在，请先重命名：" + url.lastPathComponent) }
                    let bytes = try Data(contentsOf:url,options:.mappedIfSafe)
                    _ = try project.execute("write_asset",args:["path":path,"base64":bytes.base64EncodedString()])
                }
                read()
            } catch { chat.error = error.localizedDescription }
        }
        .interactiveDismissDisabled(busy || dirty)
    }

    private var moreMenu: some View {
        Menu {
            if app.game { Button("新建游戏文件",systemImage:"doc.badge.plus") { newGameFile = "src/new.js";creatingGameFile = true }
                Button("导入游戏资源",systemImage:"square.and.arrow.down") { importingGameAssets = true } }
            if !inConversation {
                Button("描述修改", systemImage: "sparkles") { showingChanges = true }
                    .accessibilityIdentifier("studio.modify")
            }
            Button("名称与图标", systemImage: "app") {
                name = item.name; icon = item.usesCustomIcon ? item.icon : ""; renaming = true
            }
            if mode != .code { Button("编辑代码", systemImage: "chevron.left.forwardslash.chevron.right", action: openCode) }
            Button("版本记录（\(snapshots.count)）", systemImage: "clock.arrow.circlepath") { showingVersions = true }
                .disabled(snapshots.isEmpty)
            if !app.native && !app.game { Button("所有 HTML 页面") { panel = .project } }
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
        if (app.game || !original.isEmpty), let project {
            if app.game {
                GamePreview(project:project,report:{gameIssue=$0}).id(revision)
                    .overlay(alignment:.top) {
                        if let gameIssue {
                            Text(gameIssue).font(.footnote).padding()
                                .frame(maxWidth:.infinity,alignment:.leading)
                                .background(.regularMaterial)
                                .accessibilityIdentifier("game.error")
                        }
                    }
            }
            else if app.native { NativeCanvas(project: project, revision: revision, session: session) }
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

    private var editableFiles: [String] {
        guard app.game, let project else { return [app.entry] }
        return project.projectFiles.filter {
            ["html","js","mjs","json","css","svg","glsl","wgsl","vert","frag","md","txt","gltf","ts","tsx","jsx",""].contains(($0 as NSString).pathExtension.lowercased())
        }
    }

    private var editorFiles: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(editableFiles.filter { editorFileSearch.isEmpty || $0.localizedStandardContains(editorFileSearch) }, id: \.self) { path in
                        Button {
                            guard !dirty, !busy else { return }
                            codeEditor.dismissKeyboard()
                            editingFile = path; read(); showingEditorFiles = false
                        } label: {
                            HStack(spacing: 12) {
                                Image(systemName: "doc.text").foregroundStyle(.secondary)
                                VStack(alignment: .leading, spacing: 4) {
                                    Text((path as NSString).lastPathComponent).foregroundStyle(.primary)
                                    Text((path as NSString).deletingLastPathComponent.isEmpty ? CodeLanguage.label(path) : (path as NSString).deletingLastPathComponent)
                                        .font(.caption.monospaced()).foregroundStyle(.secondary)
                                }
                                Spacer()
                                if path == editingFile { Image(systemName: "checkmark").foregroundStyle(.tint) }
                            }.frame(minHeight: 44)
                        }.disabled(dirty || busy).accessibilityIdentifier("editor.file.\(path)")
                    }
                } footer: {
                    Text(dirty ? "保存当前修改后即可切换文件。" : "\(editableFiles.count) 个可编辑文件")
                }
            }
            .searchable(text: $editorFileSearch, placement: .navigationBarDrawer(displayMode: .always), prompt: "搜索文件或路径")
            .pageListBackground()
            .navigationTitle("项目文件").navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("完成") { showingEditorFiles = false } } }
        }.presentationDetents([.large]).presentationDragIndicator(.visible)
    }

    private var editorHeader: some View {
        HStack(spacing: 4) {
            Button {
                codeEditor.dismissKeyboard(); editorFileSearch = ""; showingEditorFiles = true
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: "doc.text").font(.title3).foregroundStyle(.secondary)
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text((editingFile as NSString).lastPathComponent)
                                .font(.subheadline.weight(.semibold)).lineLimit(1).truncationMode(.middle)
                            Image(systemName: "chevron.down").font(.caption2.weight(.semibold)).foregroundStyle(.secondary)
                        }
                        Text(CodeLanguage.label(editingFile) + " · \(codeEditor.lines) 行" + (dirty ? " · 未保存" : " · 已保存"))
                            .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    }
                }.frame(maxWidth: .infinity, minHeight: 44, alignment: .leading).contentShape(Rectangle())
            }.buttonStyle(.plain).accessibilityLabel("切换文件，当前为 " + editingFile).accessibilityIdentifier("editor.files")
            Button { codeEditor.find() } label: { Image(systemName: "magnifyingglass").frame(width: 44, height: 44) }
                .buttonStyle(.plain).accessibilityLabel("查找与替换").accessibilityIdentifier("editor.find").disabled(busy)
            Menu {
                Section("代码显示") {
                    Toggle("显示行号", isOn: $codeLineNumbers)
                    Toggle("自动换行", isOn: $codeWrapsLines)
                }
                Section("字号 · \(Int(codeFontSize))") {
                    Button("放大字号", systemImage: "textformat.size.larger") { codeFontSize = min(22, codeFontSize + 1) }.disabled(codeFontSize >= 22)
                    Button("缩小字号", systemImage: "textformat.size.smaller") { codeFontSize = max(11, codeFontSize - 1) }.disabled(codeFontSize <= 11)
                    Button("恢复默认字号") { codeFontSize = 14 }
                }
            } label: { Image(systemName: "textformat.size").frame(width: 44, height: 44) }
                .accessibilityLabel("编辑器显示设置").accessibilityIdentifier("editor.options")
        }.padding(.horizontal, 16).padding(.vertical, 6)
            .background(Color(uiColor: .secondarySystemGroupedBackground))
    }

    private var editor: some View {
        VStack(spacing: 0) {
            editorHeader
            Divider()
            SourceEditor(text: $source, path: editingFile, state: codeEditor,
                         fontSize: min(22, max(11, codeFontSize)), lineNumbers: codeLineNumbers, wrapsLines: codeWrapsLines)
                .id(editingFile).disabled(busy)
            Divider()
            HStack(spacing: 4) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("行 \(codeEditor.line) · 列 \(codeEditor.column)").font(.caption.monospacedDigit())
                        .accessibilityIdentifier("editor.position")
                    Text(app.game ? ByteCountFormatter.string(fromByteCount: Int64(source.utf8.count), countStyle: .file) : "\(source.utf8.count) / 24000 字节")
                        .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }.lineLimit(1).minimumScaleFactor(0.7)
                Spacer(minLength: 0)
                Button { codeEditor.undo() } label: { Image(systemName: "arrow.uturn.backward").frame(width: 44, height: 44) }
                    .buttonStyle(.plain).disabled(!codeEditor.canUndo || busy).accessibilityLabel("撤销").accessibilityIdentifier("editor.undo")
                Button { codeEditor.redo() } label: { Image(systemName: "arrow.uturn.forward").frame(width: 44, height: 44) }
                    .buttonStyle(.plain).disabled(!codeEditor.canRedo || busy).accessibilityLabel("重做").accessibilityIdentifier("editor.redo")
                Button { codeEditor.dismissKeyboard(); save(source) } label: {
                    Text(saving ? "检查中…" : "保存并预览")
                        .font(.subheadline.weight(.semibold)).foregroundStyle(.primary)
                        .fixedSize().padding(.horizontal, 16).frame(height: 40)
                        .modifier(StudioFloatingSurface(interactive: true))
                        .padding(.vertical, 2).contentShape(Rectangle())
                }.buttonStyle(.plain).disabled(!canSave).opacity(canSave ? 1 : 0.45)
                    .accessibilityIdentifier("studio.save")
            }.padding(.horizontal, 12).padding(.vertical, 8)
        }.foregroundStyle(Color.conversationText)
    }

}

private struct StudioConversation: View {
    @EnvironmentObject private var chat: LocalChat
    let isNew: Bool
    @State private var models = false
    @State private var preparingPhotos = false
    @FocusState private var typing: Bool

    var body: some View {
        ConversationScrollView {
            VStack(alignment: .leading, spacing: 22) {
                if chat.conversation.messages.isEmpty {
                    Text(isNew ? "描述你希望这个应用做什么。" : "告诉我哪里需要调整，现有功能和数据会保留。")
                        .foregroundStyle(.secondary).padding(.vertical, 16)
                }
                ForEach(chat.conversation.messages) { message in
                    MessageBlock(message: message, progress: message.id == chat.conversation.messages.last?.id ? chat.phase : nil)
                }
            }.padding(18)
        }.modifier(ConversationKeyboardDismissal(focus: $typing))
        .background(Color.pageBackground.ignoresSafeArea())
        .safeAreaInset(edge: .bottom, spacing: 0) { composer }
        .onDisappear { typing = false }
        .sheet(isPresented: $models) { ModelSheet() }
        .alert("提示", isPresented: Binding(get: { !models && chat.error != nil }, set: { if !$0 { chat.error = nil } })) {
            Button("好") { chat.error = nil }
        } message: { Text(chat.error ?? "") }
    }

    private var composer: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !chat.draftImages.isEmpty {
                DraftPhotoStrip(images: $chat.draftImages, text: $chat.draft, loading: $preparingPhotos)
            }
            if preparingPhotos { ProgressView("正在处理图片…").font(.caption).padding(.horizontal, 8) }
            TextField(isNew ? "描述应用功能" : "例如，把标题改成“每日喝水”", text: $chat.draft, axis: .vertical)
                .lineLimit(1...5).focused($typing).padding(.horizontal, 8).padding(.top, 8)
                .frame(minHeight: 46, alignment: .topLeading).tint(.conversationSend)
                .accessibilityLabel(isNew ? "描述需求" : "修改需求").accessibilityIdentifier("studio.change")
            HStack(alignment: .bottom, spacing: 6) {
                ChatPhotoPicker(images: $chat.draftImages, loading: $preparingPhotos) { typing = false }
                ModelDestinationRow { typing = false; models = true }
                    .frame(maxWidth: .infinity, alignment: .leading)
                if typing {
                    Button { typing = false } label: {
                        Image(systemName: "keyboard.chevron.compact.down").frame(width: 36, height: 44)
                    }.accessibilityLabel("收起键盘")
                }
                Button {
                    if chat.phase != nil { chat.stop() }
                    else if chat.choice == .unselected { typing = false; models = true }
                    else { typing = false; chat.send() }
                } label: {
                    Image(systemName: chat.phase == nil ? "arrow.up" : "stop.fill")
                        .font(.headline).foregroundStyle(.white).frame(width: 44, height: 44)
                        .background(Color.conversationSend, in: Circle())
                }
                .disabled(chat.phase == nil && (chat.busy || preparingPhotos ||
                    (!chat.draftImages.isEmpty && !chat.acceptsImages && chat.choice != .unselected) ||
                    chat.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
                .accessibilityLabel(chat.phase == nil ? "发送修改" : "停止生成")
                .accessibilityIdentifier("studio.send")
            }
        }.padding(12).modifier(StudioFloatingSurface())
            .padding(.horizontal, 14).padding(.bottom, 8)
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
            .pageListBackground()
            .navigationTitle("版本记录").navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("完成") { dismiss() } } }
            .alert("恢复此版本？", isPresented: Binding(get: { selected != nil }, set: { if !$0 { selected = nil } }), presenting: selected) { url in
                Button("取消", role: .cancel) { }
                Button("恢复代码") { restore(url); dismiss() }
            } message: { _ in Text("当前代码会自动归档，应用数据保持不变。") }
        }
    }
}
