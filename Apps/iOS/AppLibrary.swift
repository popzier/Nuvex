import SwiftUI

extension LocalChat {
    // A migrated conversation may still use the beginning of the request as its name.
    // Resolve a short display title without rewriting the manifest or executing the page.
    private func desktopItem(_ item: MiniApp, in project: CodingWorkspace) -> MiniApp {
        guard !item.native, !item.game,
              let thread = history.first(where: { $0.id == item.id }),
              item.name == String(thread.title.prefix(16)),
              let html = try? project.execute("read_file", args: ["path": item.entry]) else { return item }
        for tag in ["title", "h1", "button"] {
            let pattern = "<\(tag)\\b[^>]*>([^<>]{1,80})</\(tag)>"
            guard let regex = try? NSRegularExpression(pattern: pattern, options: .caseInsensitive),
                  let match = regex.firstMatch(in: html, range: NSRange(html.startIndex..., in: html)),
                  let range = Range(match.range(at: 1), in: html) else { continue }
            let title = html[range].trimmingCharacters(in: .whitespacesAndNewlines)
            if !title.isEmpty {
                var display = item
                display.name = title
                return display
            }
        }
        return item
    }

    func libraryItems() throws -> [MiniApp] {
        let fm = FileManager.default
        var result = [MiniApp]()
        let roots = try fm.contentsOfDirectory(at:CodingWorkspace.library, includingPropertiesForKeys:[.isSymbolicLinkKey])
        for folder in roots {
            guard let id = UUID(uuidString:folder.lastPathComponent),
                  try folder.resourceValues(forKeys:[.isSymbolicLinkKey]).isSymbolicLink != true else { continue }
            let manifest = folder.appendingPathComponent("app.json")
            if fm.fileExists(atPath:manifest.path) {
                do {
                    let project = try CodingWorkspace(id: id)
                    var item = try project.app()
                    if let source = try? project.file(item.entry),
                       let modified = try? source.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate {
                        item.updated = max(item.updated, modified)
                    }
                    result.append(desktopItem(item, in: project))
                }
                catch { self.error = "有一个应用清单无法读取，文件仍保留。"+error.localizedDescription }
            } else if let thread = history.first(where:{ $0.id == id }) {
                let p = try CodingWorkspace(id:id)
                guard let first = p.htmlFiles.first else { continue }
                let item = MiniApp(id:id,name:String(thread.title.prefix(16)),icon:"🌐",
                                   entry:p.htmlFiles.first(where:{$0.lastPathComponent=="index.html"})?.lastPathComponent ?? first.lastPathComponent,
                                   updated:thread.updated)
                try item.save(in:p)
                result.append(desktopItem(item, in: p))
            }
        }
        result.sort { $0.updated < $1.updated }
        var used = Set<String>()
        for i in result.indices where !result[i].usesCustomIcon {
            let app = result[i]
            let base = app.suggestedIcon ?? IconDesign.automatic(for: app)
            let selected = base.distinct(from: used, seed: app.id.uuid.0)
            used.insert(selected.key)
            if app.suggestedIcon?.key != selected.key {
                // Persist only icon metadata. Display titles may be derived from legacy HTML.
                let project = try CodingWorkspace(id: app.id)
                var saved = try project.app()
                saved.suggestedIcon = selected
                try saved.save(in: project)
                result[i].suggestedIcon = selected
            }
        }
        return result.reversed()
    }

    func openApp(_ item: MiniApp) {
        var thread = history.first { $0.id == item.id } ?? Conversation(id:item.id)
        thread.coding = true
        open(thread)
    }

    @discardableResult func duplicate(_ item: MiniApp) throws -> MiniApp {
        let original = try CodingWorkspace(id:item.id)
        var copy = MiniApp(id:UUID(),name:item.name+" 副本",icon:item.icon,entry:item.entry, suggestedIcon:item.suggestedIcon, customIcon:item.customIcon, summary:item.summary)
        copy.runtime = item.runtime
        let target = try CodingWorkspace(id:copy.id)
        try copy.save(in:target)
        let names = item.game ? original.projectFiles : item.native ? [item.entry] : original.htmlFiles.map(\.lastPathComponent)
        for name in names {
            let file = try original.file(name)
            if FileManager.default.fileExists(atPath:file.path) {
                let destination = try target.file(name)
                try FileManager.default.createDirectory(at:destination.deletingLastPathComponent(),withIntermediateDirectories:true)
                try FileManager.default.copyItem(at:file,to:destination)
            }
        }
        try copy.save(in:target)
        return copy
    }

    func deleteApp(_ item: MiniApp) throws {
        guard phase == nil else { throw LocalFailure("请先停止生成") }
        let p = try CodingWorkspace(id:item.id)
        for credential in try AppServiceSettings.load(p).credentials { try APIKeyStore.write("",for:credential.id) }
        try FileManager.default.removeItem(at:p.root)
        LocalReminder.clear(p)
        history.removeAll { $0.id == item.id }
        if conversation.id == item.id { open() }
        persist()
    }
}

enum StudioMode: String, CaseIterable {
    case preview = "预览", chat = "对话", code = "代码", run = "运行"
}
struct StudioRoute: Identifiable {
    let item: MiniApp
    var mode: StudioMode
    var prompt: String? = nil
    var id: UUID { item.id }
}

private enum MainTab: Hashable { case apps, conversation, settings }

struct AppLibrary: View {
    @EnvironmentObject private var chat: LocalChat
    @Environment(\.dynamicTypeSize) private var typeSize
    @State private var apps = [MiniApp]()
    @State private var runnable = Set<UUID>()
    @State private var route: StudioRoute?
    @State private var tab: MainTab = .apps
    @State private var creating = false
    @State private var ideaImages: [ChatPhoto] = []
    @State private var showingCreationHistory = false
    @State private var selectedProject: MiniApp?
    @State private var suspendedChat: (thread: Conversation, draft: String, photos: [ChatPhoto])?
    @State private var initialized = false
    @State private var search = ""
    @State private var alphabetical = false
    @State private var rename: MiniApp?
    @State private var name = ""
    @State private var icon = ""
    @State private var deleting: MiniApp?
    @State private var activeMenu: UUID?
    @AppStorage("newAppIdea") private var idea = ""

    private var matches: [MiniApp] {
        let filtered = apps.filter {
            search.isEmpty || $0.name.localizedStandardContains(search)
                || ($0.summary?.localizedStandardContains(search) ?? false)
        }
        return alphabetical ? filtered.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending } : filtered
    }

    private func reload() {
        do {
            apps = try chat.libraryItems()
            runnable = Set(apps.filter { item in
                (try? CodingWorkspace(id: item.id).hasSource(for: item)) == true
            }.map(\.id))
        } catch { chat.error = error.localizedDescription }
    }

    private func perform(_ action: () throws -> Void) {
        do { try action(); reload() }
        catch { chat.error = error.localizedDescription }
    }

    private func launch(_ item: MiniApp, _ mode: StudioMode, prompt: String? = nil) {
        guard chat.phase == nil else { chat.error = "请先完成或停止当前生成。"; return }
        if mode == .run && !chat.busy { chat.releaseResources() }
        suspendedChat = (chat.conversation, chat.draft, chat.draftImages)
        chat.openApp(item)
        if prompt != nil {
            chat.draftImages = ideaImages
            ideaImages = []
        }
        route = StudioRoute(item: item, mode: mode, prompt: prompt)
    }

    private func create(_ start: NewAppStart) {
        guard chat.phase == nil else { chat.error = "请先停止当前生成。"; return }
        if case .generate = start {
            guard !chat.busy else { chat.error = "请等待当前任务结束。"; return }
        }
        let request: String
        let title: String
        let mode: StudioMode
        switch start {
        case .generate(let text):
            request = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !request.isEmpty, chat.choice != .unselected else { return }
            title = String(request.prefix(12)); mode = .chat
        case .sample:
            request = ""; title = "计数器"; mode = .preview
        case .code:
            request = ""; title = "未命名应用"; mode = .code
        case .game:
            request = ""; title = "星光收集"; mode = .preview
        }
        var item = MiniApp(id: UUID(), name: title, icon: "")
        let game = (try? APISkillCatalog.bundled().select(question:request,source:"")) == .game || { if case .game = start { return true }; return false }()
        if game { item.runtime = GameProject.runtime; item.entry = "index.html" }
        item.summary = request.isEmpty ? (title == "计数器" ? "轻点计数，随时撤销" : nil) : String(request.prefix(160))
        item.suggestedIcon = .automatic(for: item, hint: request)
        do {
            let project = try CodingWorkspace(id: item.id)
            try item.save(in: project)
            if game { try GameProject.prepare(project, sample: request.isEmpty) }
            if case .sample = start { try project.saveSource(NativeScript.sample, name: item.entry) }
            if !request.isEmpty { idea = "" }
            reload()
            tab = .apps
            launch(item, mode, prompt: request.isEmpty ? nil : request)
        } catch { chat.error = error.localizedDescription }
    }

    @ViewBuilder private var emptyLibrary: some View {
        ContentUnavailableView {
            Label("做一个每天都用得上的小工具", systemImage: "square.grid.2x2")
        } description: {
            Text("描述一个想法，或先从计数器开始。")
        } actions: {
            Button("前往创作", systemImage: "plus", action: showCreation)
                .buttonStyle(.borderedProminent).disabled(chat.phase != nil)
            Button("试试计数器") { create(.sample) }.disabled(chat.phase != nil)
        }
    }

    private func card(_ item: MiniApp, draft: Bool) -> some View {
        LibraryCard(app: item, draft: draft, activeMenu: $activeMenu,
                    open: { launch(item, draft ? .preview : .run) }) {
                Button("编辑", systemImage: "pencil") { activeMenu = nil; launch(item, .preview) }
                Button("名称与图标", systemImage: "app") {
                    activeMenu = nil
                    name = item.name; icon = item.usesCustomIcon ? item.icon : ""; rename = item
                }
                Button("复制应用", systemImage: "doc.on.doc") { activeMenu = nil; perform { try chat.duplicate(item) } }
                Button("删除应用", systemImage: "trash", role: .destructive) { activeMenu = nil; deleting = item }
            }
    }

    private func section(_ title: String, items: [MiniApp], columns: [GridItem], draft: Bool) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title).font(.subheadline.weight(.medium)).foregroundStyle(.secondary)
                .accessibilityAddTraits(.isHeader)
            LazyVGrid(columns: columns, spacing: 12) {
                ForEach(items) { card($0, draft: draft) }
            }
        }
    }

    private var library: some View {
        GeometryReader { geometry in
            let count = typeSize.isAccessibilitySize ? 1 : geometry.size.width > 700 ? 3 : 2
            let columns = Array(repeating: GridItem(.flexible(), spacing: 12), count: count)
            ScrollView {
                if apps.isEmpty {
                    emptyLibrary.padding(.top, 36)
                } else if matches.isEmpty {
                    ContentUnavailableView.search(text: search).padding(.top, 36)
                } else {
                    VStack(alignment: .leading, spacing: 28) {
                        let ready = matches.filter { runnable.contains($0.id) }
                        let drafts = matches.filter { !runnable.contains($0.id) }
                        if !ready.isEmpty {
                            section("\(ready.count) 个应用", items: ready, columns: columns, draft: false)
                        }
                        if !drafts.isEmpty {
                            section("草稿 · \(drafts.count)", items: drafts, columns: columns, draft: true)
                        }
                    }.padding(18)
                }
            }.scrollDismissesKeyboard(.interactively)
                .scrollDisabled(activeMenu != nil)
        }
    }

    private var applications: some View {
        NavigationStack {
            library
                .background(Color.pageBackground.ignoresSafeArea())
                .navigationTitle("应用")
                .searchable(text: $search, placement: .navigationBarDrawer(displayMode: .always), prompt: "搜索应用")
                .toolbar {
                    ToolbarItemGroup(placement: .topBarTrailing) {
                        Menu {
                            Picker("排序", selection: $alphabetical) {
                                Text("最近修改").tag(false)
                                Text("名称").tag(true)
                            }
                        } label: {
                            Image(systemName: "arrow.up.arrow.down")
                        }.accessibilityLabel("应用排序")
                        Button(action: showCreation) {
                            Image(systemName: "plus")
                        }.accessibilityLabel("前往创作").accessibilityIdentifier("library.create")
                            .disabled(chat.phase != nil)
                    }
                }
        }
    }

    private func showCreation() {
        creating = true
        tab = .conversation
    }

    private func closeStudio() {
        if let saved = suspendedChat {
            chat.open(saved.thread)
            chat.draft = saved.draft
            chat.draftImages = saved.photos
            suspendedChat = nil
        }
        reload()
    }

    var body: some View {
        TabView(selection: $tab) {
            applications
                .tabItem { Image(uiImage: TabIconPalette.image("square.grid.2x2.fill")).renderingMode(.template).accessibilityLabel("应用") }
                .tag(MainTab.apps)
            ChatView(creating: $creating, idea: $idea, ideaImages: $ideaImages, create: create, settings: { tab = .settings },
                     showCreationHistory: { showingCreationHistory = true })
                .tabItem { Image(uiImage: TabIconPalette.image("bubble.left.and.bubble.right.fill")).renderingMode(.template).accessibilityLabel("对话") }
                .tag(MainTab.conversation)
            ModelSheet(embedded: true)
                .tabItem { Image(uiImage: TabIconPalette.image("gearshape.fill")).renderingMode(.template).accessibilityLabel("设置") }
                .tag(MainTab.settings)
        }
        .tint(Color(uiColor: TabIconPalette.selected))
        .task {
            guard !initialized else { return }
            initialized = true
            reload()
            let appIDs = Set(apps.map(\.id))
            if let recent = chat.history.first(where: { $0.coding != true && !appIDs.contains($0.id) }) {
                chat.open(recent)
            }
            await chat.scan()
            #if DEBUG && targetEnvironment(simulator)
            if ProcessInfo.processInfo.environment["NUVEX_BACKGROUND_CHECK"] == "1" {
                tab = .conversation
                do { try chat.beginBackgroundCheck() } catch { chat.error = error.localizedDescription }
                return
            }
            if ProcessInfo.processInfo.environment["STUDIO_CHECK_GAME"] == "1" { await chat.checkGameWorkspace() }
            if ProcessInfo.processInfo.environment["STUDIO_CHECK_MAC"] == "1" {
                tab = .conversation
                await chat.checkMac()
            }
            if ProcessInfo.processInfo.environment["STUDIO_CHECK_PROVIDERS"] == "1" {
                await chat.checkProviders(); reload()
            }
            #endif
            #if DEBUG
            if let key = ProcessInfo.processInfo.environment["QWEN_STUDIO_OPEN"],
               let item = apps.first(where: { $0.id.uuidString == key }) {
                launch(item, StudioMode(rawValue: ProcessInfo.processInfo.environment["QWEN_STUDIO_MODE"] ?? "") ?? .run)
            }
            #endif
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
            chat.releaseResources(memoryWarning: true)
        }
        .sheet(isPresented: $showingCreationHistory, onDismiss: {
            guard let item = selectedProject else { return }
            selectedProject = nil
            launch(item, .chat)
        }) {
            CreationHistorySheet(apps: apps) { selectedProject = $0 }
        }
        .fullScreenCover(item: $route, onDismiss: closeStudio) { AppStudio(route: $0) }
        .alert("名称与图标", isPresented: Binding(get: { rename != nil }, set: { if !$0 { rename = nil } })) {
            TextField("名称", text: $name)
            TextField("自定义表情，留空自动生成", text: $icon)
            Button("取消", role: .cancel) { }
            Button("保存") {
                guard var item = rename else { return }
                item.name = String(name.trimmingCharacters(in: .whitespacesAndNewlines).prefix(30))
                let emoji = String(icon.trimmingCharacters(in: .whitespacesAndNewlines).prefix(1))
                if !emoji.isEmpty { item.icon = emoji; item.customIcon = true }
                else if item.usesCustomIcon {
                    item.icon = ""; item.customIcon = false
                    if item.suggestedIcon == nil { item.suggestedIcon = .automatic(for: item) }
                }
                perform { try item.save(in: CodingWorkspace(id: item.id)) }
            }.disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .alert("删除应用及全部数据？", isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }), presenting: deleting) { item in
            Button("取消", role: .cancel) { }
            Button("删除", role: .destructive) { perform { try chat.deleteApp(item) } }
        } message: { Text("「\($0.name)」的代码、版本、对话与数据将从本机移除。") }
        .alert("提示", isPresented: Binding(get: { route == nil && tab == .apps && chat.error != nil }, set: { if !$0 { chat.error = nil } })) {
            Button("好") { chat.error = nil }
        } message: { Text(chat.error ?? "") }
    }
}

private struct LibraryCard<Actions: View>: View {
    @Environment(\.colorScheme) private var scheme
    let app: MiniApp
    let draft: Bool
    @Binding var activeMenu: UUID?
    let open: () -> Void
    @ViewBuilder var actions: () -> Actions

    private let shape = RoundedRectangle(cornerRadius: 22, style: .continuous)
    private var design: IconDesign { app.suggestedIcon ?? .automatic(for: app) }

    var body: some View {
        ZStack(alignment: .topTrailing) {
            Button(action: open) {
                VStack(alignment: .leading, spacing: 12) {
                    HStack {
                        HomeIcon(app: app, size: 36)
                        Spacer(minLength: 40)
                    }
                    Text(app.name).font(.headline).lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    if draft {
                        Label("继续创作", systemImage: "pencil").font(.caption).foregroundStyle(.secondary)
                    } else if let summary = app.summary, !summary.isEmpty {
                        Text(summary).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 0)
                }
                .padding(16).frame(maxWidth: .infinity, minHeight: 158, alignment: .topLeading)
                .contentShape(shape)
            }
            .buttonStyle(.plain)
            .accessibilityLabel((draft ? "继续创作" : "运行") + app.name)
            .accessibilityIdentifier("library.open.\(app.id.uuidString)")
            Button { activeMenu = app.id } label: {
                Image(systemName: "ellipsis").font(.headline)
                    .frame(width: 44, height: 44).contentShape(Rectangle())
            }.buttonStyle(.plain).padding(5)
                .accessibilityLabel("更多操作，" + app.name)
                .accessibilityIdentifier("library.more.\(app.id.uuidString)")
                .popover(isPresented: Binding(get: { activeMenu == app.id },
                                              set: { if !$0, activeMenu == app.id { activeMenu = nil } }),
                         attachmentAnchor: .rect(.bounds), arrowEdge: .top) {
                    VStack(alignment: .leading, spacing: 0) {
                        actions()
                    }
                    .buttonStyle(LibraryActionButtonStyle())
                    .padding(8).frame(minWidth: 220)
                    .presentationCompactAdaptation(.popover)
                }
        }
        .background(design.background.opacity(scheme == .dark ? 0.24 : 0.12))
        .background(Color(uiColor: .systemGroupedBackground))
        .clipShape(shape)
        .contentShape(shape)
    }
}

private struct LibraryActionButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
            .padding(.horizontal, 12)
            .foregroundStyle(configuration.role == .destructive ? Color.red : Color.primary)
            .background(configuration.isPressed ? Color.primary.opacity(0.08) : Color.clear,
                        in: RoundedRectangle(cornerRadius: 10))
            .contentShape(Rectangle())
    }
}

enum NewAppStart {
    case game
    case generate(String), code, sample
}

