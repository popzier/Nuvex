import SwiftUI
import UniformTypeIdentifiers

private extension Sampling {
    static func contextLabel(_ size: Int) -> String {
        size < 1024 ? "\(size) tokens" : "\(size / 1024)K tokens"
    }
}

func storage(_ amount: Int64) -> String {
    if amount >= 1_000_000_000 { return String(format: "%.2f GB", Double(amount) / 1_000_000_000) }
    if (1..<1_000_000).contains(amount) { return "不足 1 MB" }
    return String(format: "%.0f MB", Double(amount) / 1_000_000)
}

extension Inventory {
    func downloadNotice(for spec: ModelSpec) -> String {
        let amount = remaining(spec)
        if amount == 0 { return "本机已存有全部分片，将校验文件并完成安装。" }
        let verb = amount == spec.size ? "下载" : "继续下载"
        let estimate = free.map { available in
            available < amount ? "还需腾出约 \(storage(amount - available))。" :
                "完成后预计可用 \(storage(available - amount))。"
        } ?? ""
        let sources = downloads[spec.id]?.sources ?? spec.files.map(\.sourceName)
        let source = sources.joined(separator: " 和 ")
        return "下载来源：\(source)\n将\(verb)约 \(storage(amount))。\(estimate)建议使用 Wi-Fi 并保持应用在前台。"
    }
}

struct ModelSheet: View {
    var embedded = false
    @EnvironmentObject var chat: LocalChat
    @Environment(\.dismiss) var dismiss
    @State private var tuning = false

    private var modelIcon: String {
        switch chat.choice {
        case .local: return "iphone"
        case .api: return "network"
        case .mac: return "desktopcomputer"
        case .unselected: return "questionmark"
        }
    }

    private var localSummary: String {
        if chat.transfer != nil { return "下载中 " + chat.fraction.formatted(.percent) }
        if chat.importing { return "正在导入" }
        if chat.scanning { return "正在扫描" }
        let models = chat.inventory.models
        if models.isEmpty { return "下载或导入 GGUF 文件" }
        return "已安装 \(models.count) 个 · " + storage(models.reduce(Int64(0)) { $0 + $1.bytes })
    }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    ModelPickerButton {
                        HStack(spacing: 14) {
                            Image(systemName: modelIcon)
                                .font(.title2).foregroundStyle(Color.conversationAccent)
                                .frame(width: 48, height: 48)
                            VStack(alignment: .leading, spacing: 4) {
                                Text(chat.activeLabel).font(.headline).foregroundStyle(Color.conversationText)
                                Text(chat.destination).font(.subheadline).foregroundStyle(.secondary)
                            }
                            Spacer(minLength: 0)
                            Image(systemName: "chevron.up.chevron.down").font(.subheadline.bold()).foregroundStyle(.secondary)
                        }.padding(.vertical, 10).contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .disabled(chat.busy)
                    .accessibilityLabel("切换模型，当前为" + chat.activeLabel + "，" + chat.destination)
                } header: { Text("当前模型") } footer: {
                    if chat.choice == .unselected {
                        Text("请在下方连接 Mac、添加接口或下载本地模型。")
                    } else if chat.choice.isLocal {
                        Text("对话和应用创作均在本机运行。")
                    } else {
                        Text("对话和创作会将近期消息或当前源码发送给所选服务。")
                    }
                }

                Section("小程序") {
                    NavigationLink { AppServicesList() } label: { Label("权限与网络鉴权",systemImage:"hand.raised") }
                }
                Section("模型管理") {
                    NavigationLink {
                        MacManagement()
                    } label: {
                        entry("Mac 推理", "desktopcomputer", chat.pairedMac?.name ?? "扫码连接局域网内的 Mac")
                    }
                    NavigationLink {
                        APIManagement()
                    } label: {
                        entry("模型接口", "network",
                              chat.profiles.isEmpty ? "添加 OpenAI API 或兼容接口" : "已配置 \(chat.profiles.count) 个接口")
                    }
                    NavigationLink {
                        LocalModelLibrary()
                    } label: {
                        entry("本地模型", "iphone", localSummary)
                    }
                }

                Section("本地推理") {
                    Button { tuning = true } label: {
                        HStack {
                            entry("推理设置", "slider.horizontal.3", chat.resolvedMode(chat.sampling.mode).title + " · 上下文 \(Sampling.contextLabel(chat.sampling.context))")
                            Spacer(minLength: 0)
                            Image(systemName: "chevron.right").font(.footnote.bold()).foregroundStyle(.tertiary)
                        }.contentShape(Rectangle())
                    }.buttonStyle(.plain).disabled(chat.busy)
                }
                Section {
                    NavigationLink {
                        LicenseLibrary(catalog: chat.catalog)
                    } label: {
                        Label("开源许可与模型声明", systemImage: "doc.text")
                    }
                }
            }
            .pageListBackground()
            .foregroundStyle(Color.conversationText)
            .navigationTitle(embedded ? "设置" : "模型设置")
            .navigationBarTitleDisplayMode(embedded ? .large : .inline)
            .toolbar { if !embedded { Button("完成") { dismiss() } } }
            .task { if !embedded { await chat.scan() } }
            .sheet(isPresented: $tuning) { SettingsSheet() }
        }.tint(.conversationAccent).foregroundStyle(Color.conversationText)
        .alert("提示", isPresented: Binding(get: { chat.error != nil }, set: { if !$0 { chat.error = nil } })) {
            Button("好") { chat.error = nil }
        } message: { Text(chat.error ?? "") }
    }

    private func entry(_ title: String, _ symbol: String, _ detail: String) -> some View {
        HStack(spacing: 12) {
            Image(systemName: symbol).font(.body.weight(.medium)).foregroundStyle(Color.conversationAccent)
                .frame(width: 32, height: 32)
            VStack(alignment: .leading, spacing: 4) {
                Text(title).foregroundStyle(Color.conversationText)
                Text(detail).font(.subheadline).foregroundStyle(.secondary)
            }
        }.frame(minHeight: 44).padding(.vertical, 5)
    }
}

private struct APIManagement: View {
    @EnvironmentObject private var chat: LocalChat
    @State private var editor: APIProfile?

    var body: some View {
        List {
            if !chat.profiles.isEmpty {
                Section("已配置") {
                    ForEach(chat.profiles) { profile in
                        HStack {
                            Button { chat.choose(.api(profile.id)) } label: {
                                HStack {
                                    Image(systemName:chat.choice == .api(profile.id) ? "checkmark.circle.fill" : "circle").foregroundStyle(Color.conversationAccent)
                                    VStack(alignment:.leading,spacing:4) {
                                        Text(profile.label).font(.headline)
                                        Text(profile.host + " · " + profile.format.rawValue).font(.caption).foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                }.contentShape(Rectangle())
                            }.buttonStyle(.plain)
                            Button { editor = profile } label: {
                                Image(systemName:"pencil.circle").font(.title3).frame(width:44,height:44)
                            }.buttonStyle(.borderless).accessibilityLabel("编辑 " + profile.name)
                        }.disabled(chat.busy)
                    }
                }
            }
            Section("添加接口") {
                Button { editor = APIProfile(openAI:true) } label: {
                    Label("添加 OpenAI API",systemImage:"plus.circle")
                }.disabled(chat.busy)
                Button { editor = APIProfile(openAI:false) } label: {
                    Label("添加兼容接口",systemImage:"network.badge.shield.half.filled")
                }.disabled(chat.busy)
            }
        }
        .pageListBackground()
        .navigationTitle("模型接口")
        .navigationBarTitleDisplayMode(.inline)
        .sheet(item: $editor) { ProfileEditor(profile: $0) }
    }
}

private struct LocalModelLibrary: View {
    @EnvironmentObject private var chat: LocalChat
    @State private var importing = false
    @State private var removing: Installed?
    @State private var acquiring: ModelSpec?
    @State private var clearing: ModelSpec?

    var body: some View {
        library
            .pageListBackground()
            .navigationTitle("本地模型")
            .navigationBarTitleDisplayMode(.inline)
            .fileImporter(isPresented: $importing, allowedContentTypes: [.data], allowsMultipleSelection: true,
                          onCompletion: chat.receive)
            .alert("下载到本机？", isPresented: present($acquiring), presenting: acquiring) { spec in
                Button("取消", role: .cancel) {}
                Button("下载") { chat.fetch(spec) }
            } message: { spec in
                Text("\(spec.title)\n\(spec.attribution)\n" + chat.inventory.downloadNotice(for: spec))
            }
            .alert("移除模型？", isPresented: present($removing), presenting: removing) { item in
                Button("移除", role: .destructive) { Task { await chat.remove(item) } }
                Button("取消", role: .cancel) {}
            } message: { item in Text("将删除本机的 \(item.title) 文件，释放 \(storage(item.bytes))。聊天记录会保留。") }
            .alert("清除下载？", isPresented: present($clearing), presenting: clearing) { spec in
                Button("删除", role: .destructive) { Task { await chat.clearDownload(spec) } }
                Button("取消", role: .cancel) {}
            } message: { spec in
                Text("将移除 \(spec.title) 的下载缓存，约 \(storage(chat.inventory.partialBytes[spec.id] ?? 0))。已安装模型和聊天记录会保留。")
            }
    }

    private var available: [ModelSpec] {
        let installed = Set(chat.inventory.models.map(\.id))
        return chat.catalog.filter { !installed.contains($0.files.first?.name ?? "") }
    }

    private var library: some View {
        List {
            if !chat.inventory.models.isEmpty {
                Section {
                    ForEach(chat.inventory.models) { item in
                        HStack(spacing: 12) {
                            Button { chat.choose(.local(item.id)) } label: {
                                HStack(spacing: 12) {
                                    Image(systemName: chat.choice == .local(item.id) ? "checkmark.circle.fill" : "circle")
                                        .foregroundStyle(Color.conversationAccent)
                                    VStack(alignment: .leading, spacing: 5) {
                                        Text(chat.spec(for: item)?.title ?? item.title).font(.headline)
                                            .foregroundStyle(Color.conversationText)
                                        Text("\(chat.spec(for: item)?.quant ?? item.metadata.quantization) · \(storage(item.bytes)) · \(item.urls.count) 个文件")
                                            .font(.caption).foregroundStyle(.secondary)
                                    }
                                    Spacer(minLength: 0)
                                }.contentShape(Rectangle())
                            }.buttonStyle(.plain)
                            Button { removing = item } label: {
                                Image(systemName: "trash").foregroundStyle(.secondary).frame(width: 44, height: 44)
                            }.buttonStyle(.borderless).accessibilityLabel("移除 \(item.title)")
                        }
                        .disabled(chat.busy)
                        .swipeActions(allowsFullSwipe: false) {
                            Button(role: .destructive) { removing = item } label: { Label("移除", systemImage: "trash") }
                                .disabled(chat.busy)
                        }
                    }
                } header: { Text("已在本机") }
                  footer: {
                    let total = chat.inventory.models.reduce(Int64(0)) { $0 + $1.bytes }
                    Text("模型共占 \(storage(total))。移除模型后会保留聊天记录。")
                }
            }
            let stale = chat.catalog.filter { spec in
                chat.inventory.partialBytes[spec.id] != nil &&
                chat.inventory.models.contains { $0.id == spec.files.first?.name }
            }
            if !stale.isEmpty {
                Section("已安装模型的下载缓存") {
                    ForEach(stale) { spec in
                        Button(role: .destructive) { clearing = spec } label: {
                            LabeledContent("清除 \(spec.title)", value: storage(chat.inventory.partialBytes[spec.id] ?? 0))
                        }.disabled(chat.busy)
                    }
                }
            }
            Section {
                Button { importing = true } label: { Label("从「文件」导入 GGUF", systemImage: "folder") }
                Button { Task { await chat.scan() } } label: {
                    HStack {
                        Label("重新扫描", systemImage: "arrow.clockwise")
                        if chat.scanning || chat.importing { Spacer(); ProgressView() }
                    }
                }
            } footer: {
                Text("分片模型请一次选中全部文件。也可用 Finder 将文件拷入「Nuvex」，然后重新扫描。只导入可信来源的模型，并确认其许可允许你的使用方式。")
            }.disabled(chat.busy)

            if !chat.inventory.problems.isEmpty {
                Section("需要检查的文件") {
                    ForEach(chat.inventory.problems, id: \.self) { Text($0).font(.footnote) }
                }
            }
            if !available.isEmpty {
                Section {
                    ForEach(available) { spec in downloadRow(spec) }
                } header: { Text("可下载模型") }
            }
            Section {
                if let free = chat.inventory.free {
                    LabeledContent("本机可用空间", value: storage(free))
                }
                LabeledContent("推理", value: "llama.cpp · " + chat.resolvedMode(chat.sampling.mode).title)
                LabeledContent("权重", value: "内存映射 · 按需读取")
                NavigationLink("开源许可与模型声明") {
                    LicenseLibrary(catalog: chat.catalog)
                }
            }
        }
    }

    private func present<T>(_ binding: Binding<T?>) -> Binding<Bool> {
        Binding(get: { binding.wrappedValue != nil }, set: { if !$0 { binding.wrappedValue = nil } })
    }

    @ViewBuilder private func downloadRow(_ spec: ModelSpec) -> some View {
        let partial = chat.inventory.partialBytes[spec.id]
        let needed = chat.inventory.remaining(spec)
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(spec.title).font(.headline)
                Spacer()
                if chat.transfer == spec.id {
                    Button { chat.pause() } label: { Image(systemName: "pause.circle").font(.title2) }
                        .accessibilityLabel("暂停下载").buttonStyle(.borderless)
                } else {
                    Button { acquiring = spec } label: {
                        Text(needed == 0 ? "校验" : needed == spec.size ? "下载" : "继续").font(.subheadline.bold())
                            .padding(.horizontal, 12).padding(.vertical, 6).background(Color.conversationAccent.opacity(0.1), in: Capsule())
                    }.disabled(chat.busy).buttonStyle(.borderless)
                }
            }
            Text(spec.quant + "  ·  " + storage(spec.size)).font(.caption).foregroundStyle(.secondary)
            NavigationLink {
                ModelLicenseView(model: spec)
            } label: {
                Label(spec.attribution, systemImage: "doc.text")
                    .font(.caption).foregroundStyle(Color.conversationAccent)
            }
            if spec.id == "qwen4" {
                Text("主权重 9.75 GB，查找表 2.88 GB。两片都需保存到本机，推理时按需读取。低比特量化可能影响回答质量。")
                    .foregroundStyle(.secondary).font(.footnote).fixedSize(horizontal: false, vertical: true)
            }
            if chat.transfer == spec.id {
                ProgressView(value: chat.fraction)
                Text(chat.transferStatus + "  " + chat.fraction.formatted(.percent.precision(.fractionLength(1))))
                    .font(.caption).foregroundStyle(.secondary)
            } else if partial != nil || needed < spec.size {
                HStack {
                    let status = needed == 0 ? "等待校验" : "剩余 " + storage(needed)
                    Text(partial.map { "已缓存 \(storage($0))  ·  \(status)" } ?? status)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                    if let partial {
                        Button { clearing = spec } label: {
                            Image(systemName: "trash")
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                                .frame(width: 30, height: 30)
                                .background(Color.secondary.opacity(0.1), in: Circle())
                                .frame(width: 54, height: 44)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("清除 \(spec.title) 下载缓存，\(storage(partial))")
                        .disabled(chat.busy)
                    }
                }.font(.footnote)
            }
        }.padding(.vertical, 6)
    }
}

struct CreationRecord: Identifiable {
    let app: MiniApp
    let thread: Conversation
    let preview: String
    var id: UUID { app.id }

    static func matching(_ search: String, apps: [MiniApp], history: [Conversation]) -> [Self] {
        let projects = Dictionary(uniqueKeysWithValues: apps.map { ($0.id, $0) })
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        // History is most recent first. Older projects may predate the coding flag.
        return history.compactMap { thread in
            guard let app = projects[thread.id], let last = thread.messages.last else { return nil }
            if query.isEmpty || app.name.localizedStandardContains(query) {
                return Self(app: app, thread: thread, preview: last.question)
            }
            for message in thread.messages.reversed() {
                for text in [message.question, message.answer] where text.localizedStandardContains(query) {
                    return Self(app: app, thread: thread, preview: text)
                }
            }
            return nil
        }
    }
}

struct CreationHistorySheet: View {
    @EnvironmentObject private var chat: LocalChat
    @Environment(\.dismiss) private var dismiss
    @State private var search = ""
    let apps: [MiniApp]
    let select: (MiniApp) -> Void

    var body: some View {
        let records = CreationRecord.matching(search, apps: apps, history: chat.history)
        NavigationStack {
            List(records) { record in
                Button {
                    select(record.app)
                    dismiss()
                } label: {
                    HStack(spacing: 12) {
                        HomeIcon(app: record.app, size: 44)
                        VStack(alignment: .leading, spacing: 5) {
                            Text(record.app.name).font(.headline).lineLimit(1)
                            Text(record.preview).font(.subheadline).foregroundStyle(.secondary).lineLimit(2)
                            HStack {
                                Text("\(record.thread.messages.count) 轮")
                                Text(record.thread.updated, format: .dateTime.month().day().hour().minute())
                            }.font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer(minLength: 0)
                        Image(systemName: "chevron.right").font(.caption.bold()).foregroundStyle(.tertiary)
                    }.padding(.vertical, 4).contentShape(Rectangle())
                }.buttonStyle(.plain)
            }
            .overlay {
                if records.isEmpty {
                    if search.isEmpty {
                        ContentUnavailableView("还没有创作记录", systemImage: "square.and.pencil",
                                               description: Text("描述想法创建应用，或通过对话修改已有应用后，记录会出现在这里。"))
                    } else {
                        ContentUnavailableView.search(text: search)
                    }
                }
            }
            .searchable(text: $search, prompt: "搜索应用名或创作内容")
            .pageListBackground()
            .navigationTitle("创作历史").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("完成") { dismiss() } }
        }.tint(.conversationAccent).foregroundStyle(Color.conversationText)
    }
}

struct HistorySheet: View {
    @EnvironmentObject var chat: LocalChat
    @Environment(\.dismiss) var dismiss
    @State private var search = ""
    private var items: [Conversation] {
        chat.history.filter { thread in
            guard thread.coding != true else { return false }
            let manifest = CodingWorkspace.library.appendingPathComponent(thread.id.uuidString).appendingPathComponent("app.json")
            guard !FileManager.default.fileExists(atPath: manifest.path) else { return false }
            return search.isEmpty || thread.messages.contains { $0.question.localizedCaseInsensitiveContains(search)
                || $0.answer.localizedCaseInsensitiveContains(search) }
        }
    }
    var body: some View {
        NavigationStack {
            List {
                ForEach(items) { thread in
                    Button { chat.open(thread); dismiss() } label: {
                        VStack(alignment: .leading, spacing: 7) {
                            Text(thread.title).font(.headline).lineLimit(1)
                            Text(thread.updated, format: .dateTime.month().day().hour().minute())
                                .font(.caption).foregroundStyle(.secondary)
                        }.padding(.vertical, 3)
                    }.buttonStyle(.plain)
                }.onDelete { indices in
                    let ids = Set(indices.map { items[$0].id })
                    chat.erase(IndexSet(chat.history.indices.filter { ids.contains(chat.history[$0].id) }))
                }
            }
            .overlay {
                if items.isEmpty {
                    ContentUnavailableView(search.isEmpty ? "还没有对话" : "没有匹配的对话",
                                           systemImage: "bubble.left.and.bubble.right")
                }
            }
            .searchable(text: $search, prompt: "搜索本机对话")
            .pageListBackground()
            .navigationTitle("历史对话").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("完成") { dismiss() } }
        }.tint(.conversationAccent).foregroundStyle(Color.conversationText)
    }
}

struct SettingsSheet: View {
    @EnvironmentObject var chat: LocalChat
    @Environment(\.dismiss) var dismiss
    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("推理方式", selection: Binding(
                        get: { chat.resolvedMode(chat.sampling.mode) },
                        set: { chat.sampling.mode = $0 }
                    )) {
                        ForEach(chat.availableModes, id: \.self) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }
                    if chat.resolvedMode(chat.sampling.mode) == .cache {
                        Picker("专家缓存", selection: $chat.sampling.cacheMiB) {
                            Text("768 MiB").tag(768)
                            Text("2 GiB").tag(2048)
                        }
                    }
                    Picker("上下文", selection: $chat.sampling.context) {
                        ForEach(ContextWindow.choices, id: \.self) { size in
                            Text(Sampling.contextLabel(size)).tag(size)
                        }
                    }
                    if let limit = chat.model?.metadata.contextLength, limit < UInt64(chat.sampling.context) {
                        Text("当前模型最多支持 \(limit) tokens。").font(.footnote).foregroundStyle(.secondary)
                    }
                    Picker("单次回复上限", selection: $chat.sampling.maxReply) {
                        ForEach([64, 128, 256, 512].filter { $0 <= chat.sampling.context / 2 }, id: \.self) {
                            Text("\($0) tokens")
                        }
                    }
                    Stepper("CPU 线程  \(chat.sampling.threads)", value: $chat.sampling.threads, in: 1...Sampling.maxThreads)
                    HStack {
                        Text("温度")
                        Slider(value: $chat.sampling.temperature, in: 0...1, step: 0.1)
                        Text(String(format: "%.1f", chat.sampling.temperature)).monospacedDigit()
                    }
                } footer: {
                    Text("上下文按需分配，包含输入、历史和回复。实际容量受模型和可用内存限制，超出窗口时优先保留最近的对话。")
                    switch chat.resolvedMode(chat.sampling.mode) {
                    case .cache:
                        Text("专家缓存使用运行内存，不增加文件体积。2 GiB 可加快长问题的处理，内存紧张时请选 768 MiB 或改用 CPU。")
                    case .repack:
                        Text("为部分权重重新排列数据，加快连续生成。加载时会多用约 1.3 GiB 内存，磁盘文件保持不变。")
                    default:
                        EmptyView()
                    }
                }
                #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
                Section {
                    Toggle("多词元预测（MTP）", isOn: $chat.sampling.useMTP)
                        .disabled(!chat.mtpAvailable && !chat.sampling.useMTP)
                } footer: {
                    if chat.memoryNotice != nil {
                        Text("内存紧张时 MTP 会暂停。恢复原设置后可用。")
                    } else if !chat.mtpAvailable && chat.sampling.useMTP {
                        Text("当前未生效。恢复支持的设置后会自动启用。")
                    }
                    Text("仅限内置 Qwen4、CPU + 权重重排、温度 0。主模型会核对预测的词元，速度取决于命中率，开启后会多占用内存。")
                    #if QWEN_DEPTH
                    Text("根据近期命中率和候选分数决定本次预测长度。")
                    #endif
                }
                #endif
                Button("恢复默认设置") { chat.sampling = Sampling.defaults }
            }
            .onChange(of: chat.sampling.context) { _, n in chat.sampling.maxReply = min(chat.sampling.maxReply, n / 2) }
            .pageListBackground()
            .navigationTitle("推理设置").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("完成") { dismiss() } }
        }.tint(.conversationAccent).foregroundStyle(Color.conversationText)
    }
}

struct TokenSheet: View {
    @Environment(\.dismiss) var dismiss
    let usage: TokenUsage

    var body: some View {
        NavigationStack {
            List {
                Section("Token 数量") {
                    LabeledContent("本次问题", value: String(usage.user))
                    LabeledContent("模板与历史", value: String(usage.input - usage.user))
                    LabeledContent("总输入", value: String(usage.input))
                    LabeledContent("其中复用", value: String(usage.cached))
                    LabeledContent("生成输出", value: String(usage.output))
                    #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
                    if let proposed = usage.mtpProposed, let accepted = usage.mtpAccepted {
                        LabeledContent("MTP 命中 / 预测", value: proposed > 0 ? "\(accepted) / \(proposed)" : "未预测")
                    }
                    #endif
                }
                Section {
                    LabeledContent("首个 token", value: String(format: "%.2f 秒", usage.firstTokenSeconds))
                    LabeledContent("处理输入", value: rate(usage.prefillRate))
                    LabeledContent("连续生成", value: usage.decodeRate.map(rate) ?? "仅生成 1 个 token")
                    LabeledContent("总用时", value: String(format: "%.2f 秒", usage.totalSeconds))
                } header: { Text("本机速度") }
                  footer: {
                    Text("首个 token 用时包括模型准备和输入处理。输入速度只计算新处理的词元，生成速度从第一个输出词元开始计时。")
                }
            }
            .pageListBackground()
            .navigationTitle("推理统计").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("完成") { dismiss() } }
        }.tint(.conversationAccent).foregroundStyle(Color.conversationText).presentationDetents([.medium, .large])
    }

    private func rate(_ speed: Double) -> String { String(format: "%.2f tok/s", speed) }
}
