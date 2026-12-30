import SwiftUI
import VisionKit
import AVFoundation

struct PairedMac: Codable {
    let id: UUID
    let name: String
    let address: MacAddress
    var models: [SharedModel]
    var codexOverride: CodexSelection?
    var catalogNotice: String?

    var catalog: CodexCatalog? { models.first { $0.id == "relay:codex" }?.codex }
    var codexTitle: String? {
        guard let catalog else { return nil }
        return catalog.title(codexOverride ?? catalog.selection)
    }

    static var saved: Self? {
        UserDefaults.standard.data(forKey:"pairedMac").flatMap { try? JSONDecoder().decode(Self.self,from:$0) }
    }
}

extension LocalChat {
    func pairMac(_ value: String) async throws {
        guard !busy else { throw LocalFailure("请等待当前任务结束。") }
        let ticket = try MacTicket.parse(value)
        let reply = try await MacClient(ticket.address).send(.pair,token:ticket.code)
        guard let token = reply.token, Data(base64Encoded:token)?.count == 32,
              let name = reply.name, let models = reply.models else { throw LocalFailure("Mac 配对响应不完整。") }
        let mac = PairedMac(id:UUID(),name:name,address:ticket.address,models:models,catalogNotice:reply.catalogNotice)
        try APIKeyStore.write(token,for:mac.id)
        if let old = pairedMac {
            try? APIKeyStore.write("",for:old.id)
            pairedMac = nil
        }
        pairedMac = mac
    }

    func refreshMac() async throws {
        guard var mac = pairedMac else { return }
        let reply = try await MacClient(mac.address).send(.models,token:APIKeyStore.read(mac.id),body:MacCall(refreshCodex:true))
        guard let models = reply.models, pairedMac?.id == mac.id else { throw LocalFailure("模型列表不可用。") }
        mac.models = models
        mac.catalogNotice = reply.catalogNotice
        if let saved = mac.codexOverride, mac.catalog?.accepts(saved) != true {
            mac.codexOverride = nil
            if choice == .mac("relay:codex") { choose(.unselected) }
        }
        pairedMac = mac
    }

    func forgetMac() throws {
        guard !busy, let mac = pairedMac else { return }
        try APIKeyStore.write("",for:mac.id)
        pairedMac = nil
    }
}

struct MacManagement: View {
    @EnvironmentObject private var chat: LocalChat
    @State private var scanning = false
    @State private var loading = false
    @State private var problem: String?

    private func perform(_ operation: @escaping @MainActor () async throws -> Void) {
        loading = true
        problem = nil
        Task { @MainActor in
            defer { loading = false }
            do { try await operation() } catch { problem = error.localizedDescription }
        }
    }

    var body: some View {
        List {
            Section {
                if let mac = chat.pairedMac {
                    Label(mac.name,systemImage:"desktopcomputer")
                    LabeledContent("局域网地址",value:mac.address.host)
                    Button("刷新模型",systemImage:"arrow.clockwise") { perform { try await chat.refreshMac() } }
                }
                Button(chat.pairedMac == nil ? "扫码连接 Mac" : "重新扫码配对",systemImage:"qrcode.viewfinder") {
                    perform {
                        guard DataScannerViewController.isSupported, await AVCaptureDevice.requestAccess(for:.video),
                              DataScannerViewController.isAvailable else { throw LocalFailure("请使用支持扫码的 iPhone，并在系统设置中允许访问相机。") }
                        scanning = true
                    }
                }
                if let notice = chat.pairedMac?.catalogNotice { Text(notice).foregroundStyle(.secondary) }
                if loading { ProgressView() }
                if let problem { Text(problem).foregroundStyle(.red) }
            } footer: {
                Text("在同一局域网内，点击 Mac 菜单栏的Nuvex图标，开启共享后扫码。只扫描自己信任的 Mac。")
            }
            if let mac = chat.pairedMac {
                Section {
                    if mac.models.isEmpty { Text("请在 Mac 开启模型共享后刷新。") }
                    if mac.catalog != nil { CodexLink() }
                    ForEach(mac.models.filter { $0.codex == nil }) { model in
                        Button {
                            chat.choose(.mac(model.id))
                        } label: {
                            HStack {
                                VStack(alignment:.leading,spacing:4) {
                                    Text(model.name).foregroundStyle(Color.conversationText)
                                    Text(model.relayDetail ?? ByteCountFormatter.string(fromByteCount:model.bytes,countStyle:.file))
                                        .font(.caption).foregroundStyle(.secondary)
                                }
                                Spacer()
                                if chat.choice == .mac(model.id) { Image(systemName:"checkmark").foregroundStyle(.tint) }
                            }.contentShape(Rectangle())
                        }.buttonStyle(.plain)
                    }
                } header: { Text("选择 Mac 模型") } footer: {
                    Text("云端模型会经 Mac 将对话或创作内容发送给对应服务商。本地 GGUF 在 Mac 上推理。")
                }
                Section {
                    Button("忘记此 Mac",role:.destructive) { perform { try chat.forgetMac() } }
                } footer: { Text("如需重新生成配对码，请在 Mac 菜单栏解除配对。") }
            }
        }
        .disabled(loading || chat.busy)
        .pageListBackground()
        .navigationTitle("Mac 推理")
        .task { if chat.pairedMac != nil && !chat.busy { perform { try await chat.refreshMac() } } }
        .fullScreenCover(isPresented:$scanning) {
            NavigationStack {
                MacScanner { result in
                    scanning = false
                    perform { try await chat.pairMac(result.get()) }
                }
                .navigationTitle("扫描 Mac 配对码").navigationBarTitleDisplayMode(.inline)
                .toolbar { Button("取消") { scanning = false } }
            }
        }
    }
}

private struct MacScanner: UIViewControllerRepresentable {
    let finish: (Result<String,Error>) -> Void

    final class Coordinator: NSObject, DataScannerViewControllerDelegate {
        var finish: ((Result<String,Error>) -> Void)?
        init(_ parent: MacScanner) { finish = parent.finish }
        func complete(_ value: Result<String,Error>) {
            let action = finish
            finish = nil
            action?(value)
        }
        func dataScanner(_ dataScanner: DataScannerViewController,didAdd addedItems: [RecognizedItem],allItems: [RecognizedItem]) {
            for case .barcode(let code) in addedItems {
                if let text = code.payloadStringValue { complete(.success(text)); return }
            }
        }
        func dataScanner(_ dataScanner: DataScannerViewController,becameUnavailableWithError error: DataScannerViewController.ScanningUnavailable) {
            complete(.failure(error))
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(self) }
    func makeUIViewController(context: Context) -> DataScannerViewController {
        let scanner = DataScannerViewController(recognizedDataTypes:[.barcode(symbologies:[.qr])],recognizesMultipleItems:false)
        let delegate = context.coordinator
        scanner.delegate = delegate
        DispatchQueue.main.async {
            do { try scanner.startScanning() } catch { delegate.complete(.failure(error)) }
        }
        return scanner
    }
    func updateUIViewController(_ controller: DataScannerViewController,context: Context) {}
    static func dismantleUIViewController(_ controller: DataScannerViewController, coordinator: Coordinator) {
        coordinator.finish = nil
        controller.stopScanning()
    }
}

struct CodexLink: View {
    @EnvironmentObject private var chat: LocalChat
    var onSelect: (() -> Void)? = nil

    var body: some View {
        NavigationLink {
            CodexOptions(onSelect:onSelect)
        } label: {
            HStack(spacing:12) {
                Image(systemName:"cloud").foregroundStyle(.secondary)
                VStack(alignment:.leading,spacing:4) {
                    Text("Codex")
                    Text(chat.pairedMac?.codexTitle ?? "选择模型和推理强度")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if chat.choice == .mac("relay:codex") { Image(systemName:"checkmark").foregroundStyle(.tint) }
            }.frame(minHeight:44)
        }
    }
}

private struct CodexOptions: View {
    @EnvironmentObject private var chat: LocalChat
    @Environment(\.dismiss) private var dismiss
    @State private var refreshing = false
    @State private var problem: String?
    let onSelect: (() -> Void)?

    private func select(_ value: CodexSelection?) {
        guard !chat.busy else { return }
        chat.pairedMac?.codexOverride = value
        chat.choose(.mac("relay:codex"))
        if let onSelect { onSelect() } else { dismiss() }
    }

    var body: some View {
        List {
            if let catalog = chat.pairedMac?.catalog {
                Section {
                    Button { select(nil) } label: {
                        HStack {
                            VStack(alignment:.leading,spacing:4) {
                                Text("跟随 Mac 默认设置")
                                Text(catalog.title(catalog.selection)).font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            if chat.pairedMac?.codexOverride == nil { Image(systemName:"checkmark") }
                        }
                    }
                } footer: { Text("请求经 Mac 转发至 OpenAI，使用 Mac 的 Codex 账号。") }
                Section("选择模型和推理强度") {
                    ForEach(catalog.models) { model in
                        Menu {
                            ForEach(model.efforts,id:\.self) { effort in
                                let selection = CodexSelection(model:model.id,effort:effort)
                                Button { select(selection) } label: {
                                    let title = CodexOption.label(effort) + (effort == model.defaultEffort ? "（默认）" : "")
                                    if chat.pairedMac?.codexOverride == selection {
                                        Label(title,systemImage:"checkmark")
                                    } else { Text(title) }
                                }
                            }
                        } label: {
                            HStack {
                                VStack(alignment:.leading,spacing:5) {
                                    Text(model.name).fontWeight(.medium)
                                    Text(model.efforts.joined(separator:" · ")).font(.caption).foregroundStyle(.secondary)
                                }
                                Spacer()
                                if let chosen = chat.pairedMac?.codexOverride, chosen.model == model.id {
                                    Text(chosen.effort).foregroundStyle(.tint)
                                    Image(systemName:"checkmark").foregroundStyle(.tint)
                                } else { Image(systemName:"chevron.down").foregroundStyle(.secondary) }
                            }.frame(minHeight:50).contentShape(Rectangle())
                        }.buttonStyle(.plain)
                    }
                }
            } else { Text("请在 Mac 开启 Codex 转发后刷新。") }
            if let error = problem ?? chat.pairedMac?.catalogNotice { Text(error).foregroundStyle(.red) }
        }
        .pageListBackground()
        .navigationTitle("Codex").navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement:.primaryAction) {
                if refreshing { ProgressView() }
                else {
                    Button("刷新模型",systemImage:"arrow.clockwise") {
                        refreshing = true
                        problem = nil
                        Task {
                            defer { refreshing = false }
                            do { try await chat.refreshMac() } catch { problem = error.localizedDescription }
                        }
                    }
                }
            }
        }.disabled(chat.busy || refreshing)
    }
}
