import SwiftUI
import AVFoundation

extension AppRequest {
    func endpoint() throws -> URL {
        guard text.utf8.count <= 4096, let url = URL(string: text, encodingInvalidCharacters: false),
              url.scheme?.lowercased() == "https", let host = url.host(), host.contains("."),
              !host.hasSuffix("."), !host.lowercased().hasSuffix(".local"),
              host.last?.isLetter == true, url.port == nil || url.port == 443,
              url.user == nil, url.password == nil, url.fragment == nil else {
            throw LocalFailure("请使用有效的 HTTPS 域名地址，不含账号、密码或片段。")
        }
        return url
    }

    func networkRequest(project: CodingWorkspace? = nil) throws -> URLRequest {
        var request = URLRequest(url:try endpoint())
        if kind == .post {
            let bytes = Data(system.utf8)
            guard bytes.count <= 64_000, (try? JSONSerialization.jsonObject(with:bytes,options:.fragmentsAllowed)) != nil else {
                throw LocalFailure("POST 需要不超过 64 KB 的 JSON 内容")
            }
            request.httpMethod = "POST"
            request.setValue("application/json",forHTTPHeaderField:"Content-Type")
            request.httpBody = bytes
        }
        if let name = options?.auth {
            guard let project else { throw LocalFailure("请在当前小程序的权限与鉴权中配置网络凭证") }
            let saved = try AppServiceSettings.load(project)
            guard let credential = saved.credentials.first(where:{$0.name == name}) else { throw LocalFailure("未配置网络鉴权：" + String(name.prefix(40))) }
            try AppServiceSettings.validate(credential)
            guard request.url?.host()?.lowercased() == credential.host else { throw LocalFailure("鉴权配置与请求域名不匹配") }
            let token = try APIKeyStore.read(credential.id)
            guard !token.isEmpty, !token.contains("\r"), !token.contains("\n") else { throw LocalFailure("网络密钥无效，请重新配置") }
            request.setValue((credential.bearer ? "Bearer " : "") + token,forHTTPHeaderField:credential.header)
        }
        return request
    }

    func fetch(project: CodingWorkspace? = nil) async throws -> String {
        let request = try networkRequest(project:project)
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.httpCookieStorage = nil
        config.urlCredentialStorage = nil
        config.urlCache = nil
        config.timeoutIntervalForResource = 30
        #if DEBUG && targetEnvironment(simulator)
        if ProcessInfo.processInfo.environment["STUDIO_CHECK_PROVIDERS"] == "1" || ProcessInfo.processInfo.environment["STUDIO_HTTP_FIXTURE"] == "1" {
            config.protocolClasses = [ProviderFixture.self]
        }
        #endif
        let session = URLSession(configuration: config, delegate: APIProfile.NoRedirect(), delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        let (bytes, response) = try await session.bytes(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else { throw LocalFailure("HTTP 请求失败（\(status)）") }
        var data = Data()
        for try await byte in bytes {
            guard data.count < 512_000 else { throw LocalFailure("响应超过 512 KB") }
            data.append(byte)
        }
        guard let value = String(data: data, encoding: .utf8) else { throw LocalFailure("仅支持 UTF-8 文本和 JSON") }
        return value
    }
}

struct AppPermission: Identifiable {
    let id = UUID()
    let request: AppRequest
    let model: ModelChoice
    let destination: String
    let content: String
    let title: String

    @MainActor init(_ request: AppRequest, chat: LocalChat) throws {
        self.request = request
        model = chat.choice
        switch request.kind {
        case .http, .post:
            var preview = request
            preview.options = nil
            let network = try preview.networkRequest()
            title = request.kind == .post ? "允许提交数据？" : "允许访问网络？"
            destination = (network.httpMethod ?? "GET") + " · " + (network.url?.host() ?? "")
            content = (request.options?.auth.map { "鉴权配置：" + $0 + "\n\n" } ?? "") + (network.url?.absoluteString ?? "") + (request.kind == .post ? "\n\n" + request.system : "")
        case .notify:
            let reminder = try LocalReminder.parse(request.text)
            title = "允许设置提醒？"
            destination = reminder.timing
            content = reminder.title + "\n" + (reminder.body ?? "") + "\n标识：" + reminder.id
        case .cancelNotification:
            guard LocalReminder.validID(request.text) else { throw LocalFailure("无效提醒标识") }
            title = "允许取消提醒？"
            destination = "当前应用的本地通知"
            content = request.text
        case .location:
            title = "允许获取当前位置？"
            destination = "单次定位"
            content = "将当前经纬度提供给此小程序。"
        case .nearby:
            guard request.text.count <= 100 else { throw LocalFailure("搜索词过长") }
            let point = try PlacePoint.parse(request.system)
            title = "允许搜索附近地点？"
            destination = "Apple 地图"
            content = "搜索词：" + request.text + "\n中心坐标：\(point.latitude), \(point.longitude)"
        case .photo:
            guard ["pick","capture"].contains(request.text) else { throw LocalFailure("无效照片操作") }
            let camera = request.text == "capture"
            title = camera ? "允许拍照？" : "允许选择照片？"
            destination = camera ? "相机" : "系统照片选择器"
            content = "仅将你确认的一张图片保存在当前小程序中。"
        case .ai:
            title = "允许调用模型？"
            guard model != .unselected else { throw LocalFailure("请先在设置中选择模型") }
            guard request.text.utf8.count + request.system.utf8.count <= 32_000 else {
                throw LocalFailure("模型输入超过 32 KB")
            }
            destination = chat.activeLabel + " · " + chat.destination
            content = request.system.isEmpty ? request.text : request.system + "\n\n" + request.text
        }
    }
}

struct AppPermissionView: View {
    let permission: AppPermission
    let respond: (Bool, UIImage?, Bool) -> Void
    @State private var remember = false
    @State private var showingPicker = false
    @State private var selected: UIImage?
    @State private var requesting = false
    private var camera: Bool { permission.request.text == "capture" }

    private func allow() {
        guard permission.request.kind == .photo else { respond(true,nil,remember); return }
        guard camera else { showingPicker = true; return }
        requesting = true
        Task { @MainActor in
            guard UIImagePickerController.isSourceTypeAvailable(.camera),
                  await AVCaptureDevice.requestAccess(for:.video) else { respond(true,nil,remember); return }
            showingPicker = true
        }
    }

    var body: some View {
        NavigationStack {
            List {
                Section("服务") {
                    Text(permission.destination).font(.headline)
                }
                Section("请求详情") {
                    Text(permission.content).textSelection(.enabled)
                }
                if permission.canRemember { Toggle("记住对此服务的选择",isOn:$remember) }
                if permission.request.kind == .ai && !permission.model.isLocal {
                    Text("内容将发送给所选服务，可能产生费用。").foregroundStyle(.secondary)
                }
            }
            .pageListBackground()
            .navigationTitle(permission.title)
            .navigationBarTitleDisplayMode(.inline)
            .safeAreaInset(edge: .bottom) {
                HStack {
                    Button("拒绝") { respond(false,nil,remember) }.buttonStyle(.bordered)
                    Button("允许一次",action:allow).buttonStyle(.borderedProminent)
                }.controlSize(.large).disabled(requesting).padding()
            }
        }.interactiveDismissDisabled()
            .fullScreenCover(isPresented:$showingPicker,onDismiss:{ respond(true,selected,false) }) {
                DevicePhotoPicker(camera:camera) { image in
                    selected = image
                    showingPicker = false
                }.ignoresSafeArea()
            }
    }
}

struct AppServiceSettings: Codable {
    enum Decision: String, Codable, CaseIterable {
        case ask, allow, deny
        var title: String { switch self { case .ask: return "每次询问"; case .allow: return "允许"; case .deny: return "拒绝" } }
    }
    struct Rule: Codable, Identifiable {
        let id, title: String
        var decision: Decision
    }
    struct Credential: Codable, Identifiable {
        var id = UUID()
        var name: String
        var host: String
        var header: String
        var bearer: Bool
    }
    var rules = [Rule]()
    var credentials = [Credential]()
    static func load(_ project: CodingWorkspace) throws -> Self {
        let file = project.root.appendingPathComponent("services.json")
        guard FileManager.default.fileExists(atPath:file.path) else { return Self() }
        return try JSONDecoder().decode(Self.self,from:Data(contentsOf:file))
    }
    func save(_ project: CodingWorkspace, notify: Bool = true) throws {
        try JSONEncoder().encode(self).write(to:project.root.appendingPathComponent("services.json"),options:[.atomic,.completeFileProtection])
        if notify { NotificationCenter.default.post(name:.init("AppServiceSettingsChanged"),object:project.root.lastPathComponent) }
    }
    mutating func set(_ decision: Decision, for permission: AppPermission) {
        rules.removeAll { $0.id == permission.scope }
        rules.append(Rule(id:permission.scope,title:permission.destination,decision:decision))
    }
    static func validate(_ credential: Credential) throws {
        guard credential.name.range(of:#"^[A-Za-z][A-Za-z0-9_-]{0,39}$"#,options:.regularExpression) != nil,
              credential.header.range(of:#"^[A-Za-z][A-Za-z0-9-]{0,63}$"#,options:.regularExpression) != nil,
              !["host","content-length","cookie","connection","content-type"].contains(credential.header.lowercased()),
              credential.host == credential.host.lowercased(),
              let url = try? AppRequest(kind:.http,text:"https://" + credential.host,system:"").endpoint(),
              url.host() == credential.host, url.path.isEmpty || url.path == "/" else {
            throw LocalFailure("请填写英文配置名、HTTPS 域名和有效的鉴权请求头")
        }
    }
}

extension AppPermission {
    var scope: String {
        switch request.kind {
        case .http, .post: return request.kind.rawValue + ":" + ((try? request.endpoint().host()) ?? "") + ":" + (request.options?.auth ?? "none")
        case .ai: return "ai:" + destination + ":" + String(decoding:(try? JSONEncoder().encode(model)) ?? Data(),as:UTF8.self)
        case .photo: return "photo:" + request.text
        case .notify, .cancelNotification: return "notification"
        default: return request.kind.rawValue
        }
    }
    var canRemember: Bool { request.kind != .photo }
}

struct AppServicesList: View {
    @EnvironmentObject private var chat: LocalChat
    @State private var apps = [MiniApp]()
    var body: some View {
        List(apps) { app in
            NavigationLink { AppServicesEditor(app:app) } label: {
                HStack { HomeIcon(app:app,size:36); Text(app.name) }
            }
        }
        .pageListBackground()
        .navigationTitle("小程序权限与鉴权")
            .overlay { if apps.isEmpty { ContentUnavailableView("暂无小程序",systemImage:"app") } }
            .task { apps = ((try? chat.libraryItems()) ?? []).filter(\.native) }
    }
}

struct AppServicesEditor: View {
    let app: MiniApp
    @State private var settings = AppServiceSettings()
    @State private var issue: String?
    @State private var editing = false
    @State private var credential = AppServiceSettings.Credential(name:"service",host:"",header:"Authorization",bearer:true)
    @State private var secret = ""
    private var project: CodingWorkspace? { try? CodingWorkspace(id:app.id) }
    private func perform(_ action: () throws -> Void) { do { try action() } catch { issue = error.localizedDescription } }
    var body: some View {
        Form {
            Section {
                Text(app.name).font(.headline)
                Text("系统相机、定位与通知权限仍由 iOS 管理。更改本页设置会取消该应用当前的服务请求。").font(.footnote).foregroundStyle(.secondary)
            }
            Section("已请求的权限") {
                if settings.rules.isEmpty { Text("首次调用服务后会显示在这里。").foregroundStyle(.secondary) }
                ForEach(settings.rules) { rule in
                    Picker(rule.title,selection:Binding(get:{settings.rules.first(where:{$0.id == rule.id})?.decision ?? .ask},set:{ value in
                        perform {
                            guard let project, let i = settings.rules.firstIndex(where:{$0.id == rule.id}) else { return }
                            settings.rules[i].decision = value
                            try settings.save(project)
                        }
                    })) { ForEach(AppServiceSettings.Decision.allCases,id:\.self) { Text($0.title).tag($0) } }
                }
                if !settings.rules.isEmpty {
                    Button("撤销全部授权") { perform { if let project { settings.rules = []; try settings.save(project) } } }
                }
            }
            Section("网络鉴权配置") {
                ForEach(settings.credentials) { item in
                    Button {
                        credential = item; secret = ""; editing = true
                    } label: {
                        VStack(alignment:.leading) { Text(item.name); Text(item.host + " · " + item.header).font(.caption).foregroundStyle(.secondary) }
                    }
                }.onDelete { offsets in
                    perform {
                        guard let project else { return }
                        for i in offsets { try APIKeyStore.write("",for:settings.credentials[i].id) }
                        settings.credentials.remove(atOffsets:offsets)
                        try settings.save(project)
                    }
                }
                Button("添加鉴权配置") {
                    credential = .init(name:"service",host:"",header:"Authorization",bearer:true)
                    secret = ""; editing = true
                }
            }
        }
        .pageListBackground()
        .navigationTitle("权限与鉴权").navigationBarTitleDisplayMode(.inline)
            .task { perform { if let project { settings = try .load(project) } } }
            .sheet(isPresented:$editing) {
                NavigationStack {
                    Form {
                        TextField("配置名，例如 weather",text:$credential.name).textInputAutocapitalization(.never).autocorrectionDisabled()
                        TextField("绑定域名，例如 api.example.com",text:$credential.host).textInputAutocapitalization(.never).autocorrectionDisabled()
                        TextField("请求头，例如 Authorization 或 X-API-Key",text:$credential.header).textInputAutocapitalization(.never).autocorrectionDisabled()
                        Toggle("添加 Bearer 前缀",isOn:$credential.bearer)
                        SecureField("密钥，留空保留原密钥",text:$secret)
                        Text("脚本仅使用配置名，密钥保存在设备钥匙串。域名必须完全匹配。").font(.footnote).foregroundStyle(.secondary)
                    }
                    .pageListBackground()
                    .navigationTitle("网络鉴权")
                        .toolbar {
                            ToolbarItem(placement:.cancellationAction) { Button("取消") { secret = ""; editing = false } }
                            ToolbarItem(placement:.confirmationAction) { Button("保存") { perform {
                                guard let project else { return }
                                try AppServiceSettings.validate(credential)
                                guard !settings.credentials.contains(where:{$0.id != credential.id && $0.name == credential.name}) else { throw LocalFailure("配置名已存在") }
                                let oldSecret = try APIKeyStore.read(credential.id)
                                let token = secret.isEmpty ? oldSecret : secret
                                guard !token.isEmpty, token.utf8.count <= 8192, !token.contains("\r"), !token.contains("\n") else { throw LocalFailure("请填写有效密钥") }
                                let old = settings
                                try APIKeyStore.write(token,for:credential.id)
                                settings.credentials.removeAll { $0.id == credential.id }
                                settings.credentials.append(credential)
                                do { try settings.save(project) } catch { settings = old; try? APIKeyStore.write(oldSecret,for:credential.id); throw error }
                                secret = ""; editing = false
                            } } }
                        }
                        .alert("无法保存",isPresented:Binding(get:{issue != nil},set:{if !$0 {issue = nil}})) { Button("好") {issue = nil} } message: {Text(issue ?? "")}
                }
            }
            .alert("提示",isPresented:Binding(get:{issue != nil && !editing},set:{if !$0 {issue = nil}})) { Button("好") {issue = nil} } message: {Text(issue ?? "")}
    }
}
