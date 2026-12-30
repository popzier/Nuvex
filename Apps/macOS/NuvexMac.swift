import SwiftUI

@main enum Launcher {
    @MainActor static func main() {
        if CommandLine.arguments.contains(InferenceWorker.argument) {
            Task.detached { await InferenceWorker.run(); exit(0) }
            dispatchMain()
        }
        NuvexMac.main()
    }
}

struct NuvexMac: App {
    @StateObject private var host: ModelHost

    init() {
        let model = ModelHost()
        _host = StateObject(wrappedValue:model)
        model.initialize()
    }

    var body: some Scene {
        MenuBarExtra {
            SharingControls(host:host)
        } label: {
            Image(nsImage:MenuBarMark.image)
                .renderingMode(.original)
                .accessibilityLabel("Nuvex Mac")
                .accessibilityValue(host.working ? "推理中" : (host.running ? "共享中" : "共享已关闭"))
                .help(host.working ? host.status : (host.running ? "Nuvex · 共享中" : "Nuvex · 共享已关闭"))
        }.menuBarExtraStyle(.window)

        Window("开源许可与模型声明", id: "licenses") {
            NavigationStack {
                LicenseLibrary(catalog: ModelSpec.bundledCatalog())
            }
            .frame(minWidth: 480, minHeight: 400)
        }
        .defaultSize(width: 620, height: 580)
        .defaultLaunchBehavior(.suppressed)
        .restorationBehavior(.disabled)
    }
}

private enum Pane: String, CaseIterable {
    case connection = "设备连接"
    case local = "本地模型"
    case cloud = "云端转发"
}

private struct SharingControls: View {
    @Environment(\.openWindow) private var openWindow
    @ObservedObject var host: ModelHost
    @State private var pane = Pane.connection
    @State private var confirmRevoke = false

    private var connectionState: String {
        if host.starting { return "正在启动共享" }
        if host.problem != nil { return "共享异常" }
        if !host.running { return "共享已关闭" }
        return host.peer == nil ? "等待手机配对" : "局域网共享中"
    }

    var body: some View {
        VStack(spacing:0) {
            HStack(spacing:10) {
                Image(nsImage:NSImage(named:"BrandIcon") ?? NSApp.applicationIconImage).resizable().frame(width:42,height:42)
                    .clipShape(RoundedRectangle(cornerRadius:10,style:.continuous))
                VStack(alignment:.leading,spacing:3) {
                    Text("Nuvex").font(.title3.bold())
                    HStack(spacing:5) {
                        Circle().fill(host.problem != nil ? Color.orange : host.running ? .green : .secondary)
                            .frame(width:7,height:7)
                        Text(connectionState).font(.callout).foregroundStyle(.secondary)
                    }
                }
                Spacer()
                if host.starting { ProgressView().controlSize(.small) }
                Toggle("局域网共享",isOn:Binding(get:{host.running},set:{ enabled in
                    if enabled { host.start() } else { host.shutdown() }
                })).toggleStyle(.switch).disabled(host.starting)
            }.padding(.bottom,16)
            Picker("管理",selection:$pane) {
                ForEach(Pane.allCases,id:\.self) { Text($0.rawValue).tag($0) }
            }.labelsHidden().pickerStyle(.segmented).controlSize(.large)
            ScrollView {
                Group {
                    switch pane {
                    case .connection: connection
                    case .local: LocalControls(host:host)
                    case .cloud: RelayControls(host:host).disabled(host.working)
                    }
                }.frame(maxWidth:.infinity,alignment:.leading).padding(.vertical,18)
            }.frame(height:320).scrollBounceBehavior(.basedOnSize)
            Divider()
            activity
        }
        .padding(.horizontal,20).padding(.top,18).frame(width:440)
        .onAppear { renewIfNeeded() }
        .onDisappear { confirmRevoke = false }
        .onChange(of:pane) { _,_ in
            confirmRevoke = false
            renewIfNeeded()
        }
        .onChange(of:host.peer) { _,_ in confirmRevoke = false }
        .onChange(of:host.working) { _,working in if working { confirmRevoke = false } }
        .onChange(of:host.problem) { _,problem in if problem != nil { pane = .connection } }
    }

    private func renewIfNeeded() {
        if pane == .connection && host.running && host.peer == nil && host.expires.timeIntervalSinceNow < 60 {
            host.renew()
        }
    }

    private var connection: some View {
        VStack(alignment:.leading,spacing:16) {
            if host.running && host.peer == nil {
                HStack(spacing:20) {
                    if let qr = host.qr {
                        Image(nsImage:qr).interpolation(.none).resizable().frame(width:192,height:192)
                            .padding(14).background(.white,in:RoundedRectangle(cornerRadius:16))
                            .accessibilityLabel("一次性配对码")
                    } else {
                        Image(systemName:"qrcode").font(.system(size:58)).foregroundStyle(.secondary)
                            .frame(width:220,height:220).background(.quaternary,in:RoundedRectangle(cornerRadius:16))
                    }
                    VStack(alignment:.leading,spacing:12) {
                        Text(host.qr == nil ? "配对码已过期" : "扫码连接 iPhone").font(.title2.bold())
                        Text("手机和 Mac 接入同一局域网后，在 Nuvex 的「设置 → Mac 推理」中扫码。")
                            .foregroundStyle(.secondary).lineSpacing(3).fixedSize(horizontal:false,vertical:true)
                        if host.qr != nil {
                            HStack(spacing:5) {
                                Image(systemName:"clock")
                                Text(host.expires,style:.timer).monospacedDigit().fixedSize()
                                Text("后过期")
                            }.font(.callout).foregroundStyle(.secondary)
                        }
                        Button("刷新配对码",systemImage:"arrow.clockwise") { host.renew() }
                    }
                }
            } else if confirmRevoke && host.peer != nil {
                // Keep both actions in the menu bar panel so a second window can't steal focus.
                VStack(spacing:12) {
                    Image(systemName:"iphone.slash")
                        .font(.system(size:36,weight:.medium)).foregroundStyle(.red)
                    Text("解除与这台 iPhone 的配对？").font(.title2.bold())
                    Text("解除后，手机需要重新扫码才能使用 Mac 上的模型。")
                        .foregroundStyle(.secondary).multilineTextAlignment(.center)
                    HStack(spacing:16) {
                        Button(role:.cancel) { confirmRevoke = false } label: {
                            Text("取消").frame(width:96)
                        }.keyboardShortcut(.cancelAction)
                        Button(role:.destructive) {
                            confirmRevoke = false
                            guard host.peer != nil, !host.working else { return }
                            host.revoke()
                            host.renew()
                        } label: {
                            Text("确认解除配对").frame(width:96)
                        }.buttonStyle(.borderedProminent).tint(.red).disabled(host.working)
                    }.controlSize(.large)
                }.frame(maxWidth:.infinity,minHeight:172)
            } else {
                VStack(spacing:12) {
                    Image(systemName:host.peer != nil ? "iphone.gen3" : "desktopcomputer")
                        .font(.system(size:36,weight:.medium)).foregroundStyle(Color.accentColor)
                    Text(host.peer != nil ? "iPhone 已配对" : "连接你的 iPhone").font(.title2.bold())
                    Text(host.running ? "在手机的对话顶部选择模型，即可使用这台 Mac。" :
                         host.peer != nil ? "开启局域网共享后，已配对的手机可再次使用模型。" : "打开右上方的局域网共享，生成一次性配对码。")
                        .foregroundStyle(.secondary)
                    if host.peer != nil {
                        Button("解除配对",role:.destructive) { confirmRevoke = true }.disabled(host.working)
                    }
                }.frame(maxWidth:.infinity,minHeight:172)
                HStack(spacing:12) {
                    shortcut(.local,"cpu",host.localShared.count)
                    shortcut(.cloud,"cloud",host.relays.count)
                }
            }
            if let problem = host.problem { Text(problem).foregroundStyle(.red).fixedSize(horizontal:false,vertical:true) }
            Divider()
            HStack {
                Label("网络地址",systemImage:"network").foregroundStyle(.secondary)
                Spacer()
                if !host.running && host.addresses.count > 1 {
                    Picker("选择地址",selection:$host.ip) { ForEach(host.addresses,id:\.self) { Text($0) } }
                        .labelsHidden().fixedSize().disabled(host.starting)
                } else {
                    Text(host.ip.isEmpty ? "未连接" : host.ip + (host.running ? ":" + String(host.port) : ""))
                        .monospacedDigit().textSelection(.enabled)
                }
            }
        }
    }

    private func shortcut(_ target: Pane, _ icon: String, _ count: Int) -> some View {
        Button { pane = target } label: {
            HStack {
                Label(target.rawValue,systemImage:icon)
                Spacer()
                Text("\(count) 项").foregroundStyle(.secondary)
                Image(systemName:"chevron.right").font(.caption).foregroundStyle(.secondary)
            }.padding(12).background(.quaternary.opacity(0.5),in:RoundedRectangle(cornerRadius:12))
        }.buttonStyle(.plain)
    }

    private var activity: some View {
        HStack(spacing:10) {
            if host.working { ProgressView().controlSize(.small) }
            else { Image(systemName:host.loaded == nil ? "waveform" : "memorychip").foregroundStyle(.secondary) }
            VStack(alignment:.leading,spacing:2) {
                if let model = host.models.first(where:{ $0.id == (host.working ? host.selected : host.loaded) }) {
                    Text(model.title).fontWeight(.medium).lineLimit(1).truncationMode(.middle)
                }
                Text(host.status).font(.callout).foregroundStyle(.secondary).lineLimit(2).help(host.status)
            }
            Spacer(minLength:4)
            if host.working { Button("停止") { host.stop() } }
            else if host.loaded != nil { Button("卸载模型") { host.unload() } }
            Menu {
                Button("开源许可与模型声明…") {
                    NSApp.activate()
                    openWindow(id: "licenses")
                }
                Divider()
                Button("退出 Nuvex") { host.finish(); NSApplication.shared.terminate(nil) }.keyboardShortcut("q")
            } label: { Label("更多操作",systemImage:"ellipsis.circle").labelStyle(.iconOnly) }
                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
        }.frame(height:58)
    }
}

private struct LocalControls: View {
    @ObservedObject var host: ModelHost

    var body: some View {
        VStack(alignment:.leading,spacing:14) {
            HStack {
                VStack(alignment:.leading,spacing:4) {
                    Text("共享给手机").font(.headline)
                    Text("已选 \(host.localShared.count) / \(host.models.count) 个模型 · Qwen 3.5 及以上").foregroundStyle(.secondary)
                }
                Spacer()
                Picker("推理引擎",selection:$host.mode) {
                    Text("Metal").tag(ComputeMode.metal)
                    Text("CPU").tag(ComputeMode.cpu)
                }.frame(width:158)
            }
            VStack(spacing:0) {
                ForEach(host.models) { model in
                    if model.id != host.models.first?.id { Divider() }
                    Toggle(isOn:Binding(get:{ !host.privateIDs.contains(model.id) },set:{ enabled in
                        if enabled { host.privateIDs.remove(model.id) } else { host.privateIDs.insert(model.id) }
                    })) {
                        HStack(spacing:8) {
                            Text(model.title).fontWeight(.medium).fixedSize(horizontal:false,vertical:true)
                                .frame(maxWidth:.infinity,alignment:.leading)
                            Text(model.metadata.quantization).font(.callout.monospaced()).foregroundStyle(.secondary)
                            Text(ByteCountFormatter.string(fromByteCount:model.bytes,countStyle:.file))
                                .monospacedDigit().frame(width:76,alignment:.trailing)
                        }.padding(.vertical,12).contentShape(Rectangle())
                    }.toggleStyle(.checkbox).help(model.id)
                }
                if host.models.isEmpty {
                    if host.scanning { ProgressView("正在扫描模型").padding() }
                    else { Text("请选择包含 Qwen 3.5 或更高版本 GGUF 文件的目录。").padding(.vertical,28) }
                }
            }.padding(.horizontal,12).background(.quaternary.opacity(0.5),in:RoundedRectangle(cornerRadius:12))
            HStack {
                Label(host.folder.lastPathComponent,systemImage:"folder").lineLimit(1).truncationMode(.middle)
                    .foregroundStyle(.secondary).help(host.folder.path)
                Spacer()
                Button("选择目录…") { host.chooseFolder() }
                Button("重新扫描",systemImage:"arrow.clockwise") { host.scan() }.labelStyle(.iconOnly).help("重新扫描模型")
            }
            ForEach(host.issues,id:\.self) { Text($0).font(.caption).foregroundStyle(.secondary) }
        }.disabled(host.working || host.scanning)
    }
}

private struct RelayControls: View {
    @ObservedObject var host: ModelHost
    @State private var key = ""
    @State private var hasKey = UserDefaults.standard.bool(forKey:"hasDeepSeekKey")
    @State private var problem: String?

    private func updateKey(_ value: String) {
        do {
            let clean = value.trimmingCharacters(in:.whitespacesAndNewlines)
            guard value.isEmpty || (!clean.isEmpty && clean.rangeOfCharacter(from:.whitespacesAndNewlines) == nil) else {
                throw LocalFailure("密钥不能为空或包含空格。")
            }
            try APIKeyStore.write(clean,for:CloudRoute.keyID)
            key = ""
            hasKey = !clean.isEmpty
            UserDefaults.standard.set(hasKey,forKey:"hasDeepSeekKey")
            if !hasKey { host.relays.subtract([.flash,.pro]) }
            problem = nil
        } catch { problem = error.localizedDescription }
    }

    private func toggle(_ route: CloudRoute) -> some View {
        Toggle(route.title,isOn:Binding(get:{host.relays.contains(route)},set:{ enabled in
            if enabled { host.relays.insert(route) } else { host.relays.remove(route) }
        })).toggleStyle(.switch).controlSize(.small)
    }

    var body: some View {
        VStack(alignment:.leading,spacing:14) {
            VStack(alignment:.leading,spacing:12) {
                HStack {
                    Text("Codex").font(.headline)
                    Spacer()
                    if host.queryingCodex { ProgressView().controlSize(.small) }
                    if CloudRoute.cli == nil { Text("未找到 Codex CLI").foregroundStyle(.secondary) }
                    if host.relays.contains(.codex) {
                        Button("刷新模型",systemImage:"arrow.clockwise") { Task { await host.refreshCodex() } }
                            .labelStyle(.iconOnly).help("刷新 Codex 模型").disabled(host.queryingCodex)
                    }
                    toggle(.codex).labelsHidden().disabled(CloudRoute.cli == nil && !host.relays.contains(.codex))
                }
                if host.relays.contains(.codex) {
                    if let catalog = host.codexCatalog,
                       let current = catalog.models.first(where:{ $0.id == catalog.selection.model }) {
                        HStack(spacing:14) {
                            VStack(alignment:.leading,spacing:5) {
                                Text("默认模型").foregroundStyle(.secondary)
                                Picker("默认模型",selection:Binding(get:{current.id},set:{ id in
                                    if let model = catalog.models.first(where:{ $0.id == id }) { host.selectCodex(model.initial) }
                                })) {
                                    ForEach(catalog.models) { Text($0.name).tag($0.id) }
                                }.labelsHidden()
                            }
                            VStack(alignment:.leading,spacing:5) {
                                Text("推理强度").foregroundStyle(.secondary)
                                Picker("推理强度",selection:Binding(get:{catalog.selection.effort},set:{ effort in
                                    host.selectCodex(CodexSelection(model:current.id,effort:effort))
                                })) {
                                    ForEach(current.efforts,id:\.self) { Text(CodexOption.label($0)).tag($0) }
                                }.labelsHidden()
                            }.frame(width:160)
                        }.disabled(host.queryingCodex)
                    }
                    if let error = host.codexProblem { Text(error).foregroundStyle(.red).font(.caption) }
                } else {
                    Text("使用这台 Mac 上的 Codex 登录，手机可单独选择模型和推理强度。")
                        .font(.callout).foregroundStyle(.secondary)
                }
            }.padding(14).background(.quaternary.opacity(0.5),in:RoundedRectangle(cornerRadius:14))

            VStack(alignment:.leading,spacing:12) {
                HStack {
                    Text("DeepSeek").font(.headline)
                    Spacer()
                    if hasKey {
                        Label("已保存密钥",systemImage:"key").font(.caption).foregroundStyle(.secondary)
                        Button("移除密钥",role:.destructive) { updateKey("") }
                    }
                }
                HStack {
                    SecureField(hasKey ? "输入新密钥以替换" : "DeepSeek API Key",text:$key)
                        .textFieldStyle(.roundedBorder)
                    Button("保存") { updateKey(key) }.disabled(key.isEmpty)
                }
                if let problem { Text(problem).foregroundStyle(.red) }
                HStack {
                    toggle(.flash)
                    Spacer()
                    toggle(.pro)
                }.disabled(!hasKey)
            }.padding(14).background(.quaternary.opacity(0.5),in:RoundedRectangle(cornerRadius:14))
            Text("更改后在手机刷新模型。云端请求会将对话或源码发送给服务商，并使用你的账号额度。")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
        }
    }
}
