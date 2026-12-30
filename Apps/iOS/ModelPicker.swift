import SwiftUI

struct ModelMenu: View {
    @EnvironmentObject var chat: LocalChat
    var compact = false
    let settings: () -> Void

    var body: some View {
        ModelPickerButton(settings:settings) {
            HStack(spacing:5) {
                Image(systemName:chat.choice.isLocal ? "iphone" : "network").font(.caption)
                Text(chat.activeLabel).lineLimit(1).truncationMode(.middle)
                Image(systemName:"chevron.down").font(.caption2.bold())
            }
            .font(compact ? .footnote.weight(.medium) : .headline)
            .frame(minHeight:44)
        }.buttonStyle(.plain).disabled(chat.phase != nil)
            .accessibilityLabel("切换模型，当前为" + chat.activeLabel)
    }
}

struct ModelPickerButton<Content: View>: View {
    var settings: (() -> Void)? = nil
    @ViewBuilder var content: () -> Content
    @State private var presented = false
    @State private var openSettings = false

    var body: some View {
        Button { presented = true } label: { content() }
            .sheet(isPresented:$presented,onDismiss:{
                if openSettings { openSettings = false; settings?() }
            }) {
                NavigationStack {
                    ModelChoices()
                        .pageListBackground()
                        .navigationTitle("选择模型")
                        .navigationBarTitleDisplayMode(.inline)
                        .toolbar {
                            ToolbarItem(placement:.cancellationAction) {
                                Button("取消") { presented = false }
                            }
                            if settings != nil {
                                ToolbarItem(placement:.primaryAction) {
                                    Button("模型设置",systemImage:"slider.horizontal.3") {
                                        openSettings = true
                                        presented = false
                                    }
                                }
                            }
                        }
                }
                .presentationDetents([.fraction(0.75),.large])
                .presentationDragIndicator(.visible)
            }
    }
}

private struct ModelChoices: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var chat: LocalChat

    private func row(_ label: String, _ detail: String, choice: ModelChoice, icon: String) -> some View {
        let selected = chat.choice == choice
        return Button {
            chat.choose(choice)
            if chat.choice == choice { dismiss() }
        } label: {
            HStack(spacing:12) {
                Image(systemName:icon).frame(width:24).foregroundStyle(.secondary)
                VStack(alignment:.leading,spacing:4) {
                    Text(label).fontWeight(.medium)
                    Text(detail).font(.caption).foregroundStyle(.secondary)
                }
                .multilineTextAlignment(.leading).fixedSize(horizontal:false,vertical:true)
                .frame(maxWidth:.infinity,alignment:.leading)
                if selected { Image(systemName:"checkmark").fontWeight(.semibold).foregroundStyle(.tint) }
            }.frame(minHeight:44).contentShape(Rectangle())
        }.buttonStyle(.plain).disabled(chat.busy)
            .accessibilityAddTraits(selected ? .isSelected : [])
    }

    var body: some View {
        List {
            if chat.pairedMac?.models.isEmpty != false && chat.inventory.models.isEmpty && chat.profiles.isEmpty {
                ContentUnavailableView("暂无可用模型",systemImage:"cpu",
                    description:Text("请在模型设置中连接 Mac、添加接口或下载本地模型。"))
                    .listRowBackground(Color.clear)
            }
            if let mac = chat.pairedMac, !mac.models.isEmpty {
                Section("Mac · " + mac.name) {
                    if mac.catalog != nil { CodexLink { dismiss() } }
                    ForEach(mac.models.filter { $0.codex == nil }) { item in
                        row(item.name,item.relayDetail ?? (storage(item.bytes) + " · " + item.id),
                            choice:.mac(item.id),icon:item.provider == nil ? "desktopcomputer" : "cloud")
                    }
                }
            }
            if !chat.inventory.models.isEmpty {
                Section("本机 GGUF") {
                    ForEach(chat.inventory.models) { item in
                        row(chat.spec(for:item)?.title ?? item.title,storage(item.bytes) + " · " + item.metadata.quantization,
                            choice:.local(item.id),icon:"iphone")
                    }
                }
            }
            if !chat.profiles.isEmpty {
                Section("模型接口") {
                    ForEach(chat.profiles) { profile in
                        row(profile.label,profile.host,choice:.api(profile.id),icon:"network")
                    }
                }
            }
        }
    }
}

struct ProfileEditor: View {
    @EnvironmentObject private var chat: LocalChat
    @Environment(\.dismiss) private var dismiss
    @State private var draft: APIProfile
    @State private var key = ""
    @State private var clearKey = false
    @State private var testing = false
    @State private var result: String?
    @State private var failure: String?
    @State private var deleting = false
    private let initial: APIProfile

    init(profile: APIProfile) {
        initial = profile
        _draft = State(initialValue:profile)
    }
    private var editing: Bool { chat.profiles.contains { $0.id == initial.id } }
    private var sameAddress: Bool { initial.base == draft.base.trimmingCharacters(in:.whitespacesAndNewlines) }

    private func prepared() throws -> (APIProfile,String) {
        var profile = draft
        profile.name = draft.name.trimmingCharacters(in:.whitespacesAndNewlines)
        profile.base = draft.base.trimmingCharacters(in:.whitespacesAndNewlines)
        profile.model = draft.model.trimmingCharacters(in:.whitespacesAndNewlines)
        if profile.name.isEmpty { profile.name = profile.host }
        let typed = key.trimmingCharacters(in:.whitespacesAndNewlines)
        let secret = try (editing && sameAddress && typed.isEmpty && !clearKey) ? APIKeyStore.read(profile.id) : typed
        _ = try profile.request(messages:[],key:secret)
        return (profile,secret)
    }
    private func test() {
        testing = true
        result = nil
        Task {
            defer { testing = false }
            do {
                let (profile, secret) = try prepared()
                _ = try await profile.generate(messages:[["role":"user","content":"Reply only OK."]],key:secret)
                result = "已收到 \(profile.model) 的回复"
            } catch { failure = error.localizedDescription }
        }
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("服务") {
                    TextField("显示名称（可选）",text:$draft.name)
                    Picker("接口协议",selection:$draft.format) {
                        ForEach(APIProfile.Format.allCases,id:\.self) { Text($0.rawValue).tag($0) }
                    }
                    TextField("https://api.openai.com/v1",text:$draft.base)
                        .keyboardType(.URL).accessibilityLabel("接口基础地址")
                    TextField("模型 ID（服务商提供的模型名称）",text:$draft.model)
                    if let url = try? draft.endpoint() {
                        Text("请求地址  " + url.absoluteString).font(.caption).foregroundStyle(.secondary)
                    }
                }
                Section {
                    SecureField(editing && sameAddress ? "留空保留已存密钥" : "API Key",text:$key)
                        .textContentType(.password).disabled(clearKey)
                    if editing && sameAddress {
                        Toggle("移除已存密钥",isOn:$clearKey).onChange(of:clearKey) { _,v in if v { key = "" } }
                    }
                } header: { Text("认证") } footer: {
                    Text("密钥保存在本机钥匙串。请核对目标域名。更换地址需重新输入密钥，免认证服务可留空。")
                }
                Section {
                    Button { test() } label: {
                        HStack {
                            Text("测试连接")
                            Spacer()
                            if testing { ProgressView() }
                        }
                    }
                    if let result { Label(result,systemImage:"checkmark.circle").foregroundStyle(.green) }
                } footer: {
                    Text("测试会发送一条简短请求，可能产生费用。保存后聊天与创作改用此接口。")
                }
                if editing { Button("删除接口",role:.destructive) { deleting = true } }
            }
            .textInputAutocapitalization(.never).autocorrectionDisabled()
            .disabled(testing)
            .onChange(of:draft.base) { _,_ in key = ""; clearKey = false; result = nil }
            .onChange(of:draft.model) { _,_ in result = nil }
            .onChange(of:draft.format) { _,_ in result = nil }
            .onChange(of:key) { _,_ in result = nil }
            .onChange(of:clearKey) { _,_ in result = nil }
            .pageListBackground()
            .navigationTitle(editing ? "编辑模型接口" : "添加模型接口")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement:.cancellationAction) { Button("取消") { dismiss() }.disabled(testing) }
                ToolbarItem(placement:.confirmationAction) {
                    Button("保存并使用") {
                        do {
                            let (profile, secret) = try prepared()
                            try chat.saveProfile(profile,key:secret)
                            dismiss()
                        } catch { failure = error.localizedDescription }
                    }.disabled(testing || chat.busy)
                }
            }
            .alert("无法完成",isPresented:Binding(get:{failure != nil},set:{if !$0 { failure = nil }})) {
                Button("好") {}
            } message: { Text(failure ?? "") }
            .alert("删除接口及其密钥？",isPresented:$deleting) {
                Button("取消",role:.cancel) {}
                Button("删除",role:.destructive) {
                    do { try chat.deleteProfile(initial.id); dismiss() }
                    catch { failure = error.localizedDescription }
                }
            } message: { Text("保留已有应用和聊天记录。") }
        }.interactiveDismissDisabled(testing).tint(.conversationAccent)
    }
}
