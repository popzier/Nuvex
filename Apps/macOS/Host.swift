import SwiftUI
import Network
import Security
import CoreImage.CIFilterBuiltins

@MainActor final class ModelHost: ObservableObject {
    @Published var folder: URL
    @Published private(set) var models = [Installed]()
    @Published var issues = [String]()
    @Published var scanning = false
    @Published var privateIDs = Set(UserDefaults.standard.stringArray(forKey:"privateIDs") ?? []) {
        didSet { UserDefaults.standard.set(Array(privateIDs),forKey:"privateIDs") }
    }
    @Published var selected: String?
    @Published var mode: ComputeMode = .metal
    @Published var status = "等待请求"
    @Published var working = false
    @Published var loaded: String?
    @Published var addresses = LAN.addresses()
    @Published var ip = ""
    @Published var running = false
    @Published var starting = false
    @Published var problem: String?
    @Published var qr: NSImage?
    @Published var expires = Date.distantPast
    @Published var peer = UserDefaults.standard.string(forKey:"phoneHash") {
        didSet { UserDefaults.standard.set(peer,forKey:"phoneHash") }
    }
    let name = Host.current().localizedName ?? "我的 Mac"
    let port: UInt16
    private var worker: InferenceProcess?
    private var listener: NWListener?
    private var current: StopSignal?
    private var pin = ""
    private var pairCode: String?
    private var clients = [UUID:LANRequest]()
    private struct RetainedRequest {
        let owner: String
        let call: MacCall
        let client: LANRequest
        let created: Date
    }
    private var requests = [UUID: RetainedRequest]()
    private var initialized = false

    init(port: UInt16 = 19468) {
        self.port = port
        let args = ProcessInfo.processInfo.arguments
        let preferred = args.firstIndex(of:"--models").flatMap { args.indices.contains($0+1) ? args[$0+1] : nil }
        let saved = UserDefaults.standard.url(forKey:"folder")
        folder = preferred.map { URL(fileURLWithPath:$0,isDirectory:true) } ?? saved ?? URL.homeDirectory.appendingPathComponent("Models")
        ip = addresses.first ?? ""
    }

    @Published var relays = Set((UserDefaults.standard.stringArray(forKey:"cloudRelays") ?? []).compactMap(CloudRoute.init(rawValue:))) {
        didSet {
            UserDefaults.standard.set(relays.map(\.id),forKey:"cloudRelays")
            if relays.contains(.codex), !oldValue.contains(.codex) { Task { await refreshCodex() } }
        }
    }

    @Published private(set) var codexCatalog: CodexCatalog?
    @Published private(set) var codexProblem: String?
    @Published private(set) var queryingCodex = false
    private var discovery: Task<Void,Never>?

    func refreshCodex() async {
        guard relays.contains(.codex) else { return }
        if let discovery { await discovery.value; return }
        queryingCodex = true
        let query = Task {
            defer { queryingCodex = false; discovery = nil }
            do {
                var result = try await CodexDiscovery.fetch()
                if let data = UserDefaults.standard.data(forKey:"codexSelection"),
                   let saved = try? JSONDecoder().decode(CodexSelection.self,from:data),
                   result.accepts(saved) { result.selection = saved }
                codexCatalog = result
                codexProblem = nil
            } catch { codexProblem = error.localizedDescription }
        }
        discovery = query
        await query.value
    }

    func selectCodex(_ selection: CodexSelection) {
        guard codexCatalog?.accepts(selection) == true else { return }
        codexCatalog?.selection = selection
        UserDefaults.standard.set(try? JSONEncoder().encode(selection),forKey:"codexSelection")
    }

    var shared: [SharedModel] {
        CloudRoute.allCases.filter { relays.contains($0) }.map { route in
            var item = route.model
            if route == .codex { item.codex = codexCatalog }
            return item
        } + localShared
    }

    var localShared: [SharedModel] {
        models.filter { !privateIDs.contains($0.id) }.map { SharedModel(id:$0.id, name:$0.title, bytes:$0.bytes) }
    }

    func initialize() {
        guard !initialized else { return }
        initialized = true
        if relays.contains(.codex) { Task { await refreshCodex() } }
        scan()
        if CommandLine.arguments.contains("--share") { start() }
    }

    func scan() {
        guard !scanning, !working else { return }
        let url = folder
        unload()
        models = []
        guard FileManager.default.fileExists(atPath:url.path) else { issues = ["请选择存放 GGUF 文件的目录。"]; return }
        scanning = true
        UserDefaults.standard.set(url,forKey:"folder")
        Task {
            defer { scanning = false }
            do {
                let found = try await Task.detached(priority:.userInitiated) {
                    try ModelFiles.scan(catalog:[],in:url,excludeFromBackup:false)
                }.value
                // Both the shared catalog and /generate resolve only from this inventory.
                models = found.models.filter { ["qwen35", "qwen4exp"].contains($0.metadata.architecture) }
                issues = found.problems
                if !models.contains(where: { $0.id == selected }) { selected = models.first?.id }
            } catch { issues = [error.localizedDescription] }
        }
    }

    func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = "使用此目录"
        NSApp.activate(ignoringOtherApps:true)
        if panel.runModal() == .OK, let url = panel.url {
            if url != folder { shutdown(); revoke(); folder = url }
            scan()
        }
    }

    func unload() {
        guard !working else { return }
        loaded = nil
        status = "等待请求"
        worker?.close()
        worker = nil
    }

    func finish() {
        stop()
        shutdown()
        worker?.close(force:working)
        worker = nil
    }

    func stop() { current?.stop() }

    func generate(_ model: Installed, _ question: String, exchanges: [Exchange] = [], client: LANRequest) {
        guard !working, !scanning else { client.reply(MacReply(error:"Mac 正忙，请稍后重试。"),409); return }
        let signal = StopSignal()
        current = signal
        client.stop = signal
        working = true
        selected = model.id
        if loaded != model.id || worker?.running != true {
            worker?.close()
            worker = nil
            loaded = nil
        }
        let source = "iPhone"
        status = source + (loaded == nil ? " · 加载模型" : " · 准备输入")
        client.progress(loaded == nil ? "加载模型" : "准备输入")
        Task {
            defer { current = nil; working = false; client.stop = nil }
            do {
                try signal.check()
                let process = try worker ?? InferenceProcess()
                worker = process
                let result = try await process.generate(model,question:question,history:exchanges,mode:mode,stop:signal) { detail, partial in
                    self.status = source + " · " + detail
                    client.progress(detail,partial)
                }
                try signal.check()
                loaded = model.id
                guard !result.cutShort, !result.text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else {
                    throw LocalFailure(result.cutShort ? "达到 Mac 输出上限，请拆分需求。" : "模型返回空内容。")
                }
                status = String(format:"%@ · %d token · %.1f token/s · %.1f 秒",source,result.count,result.usage.decodeRate ?? 0,result.usage.totalSeconds)
                client.reply(MacReply(model:model.id,text:result.text))
            } catch {
                worker?.close(force:true)
                worker = nil
                loaded = nil
                status = signal.stopped ? "已停止推理" : error.localizedDescription
                client.reply(MacReply(error:status),422)
            }
        }
    }

    private func forward(_ route: CloudRoute, _ text: String, prior: [Exchange], codex: CodexSelection?, client: LANRequest) {
        guard relays.contains(route) else {
            client.reply(MacReply(error:"Mac 未开启此转发，请刷新列表。"),403); return
        }
        guard !working else { client.reply(MacReply(error:"Mac 正忙，请稍后重试。"),409); return }
        let signal = StopSignal()
        current = signal
        client.stop = signal
        working = true
        selected = nil
        let selection = route == .codex ? (codex ?? codexCatalog?.selection) : nil
        if let selection, codexCatalog?.accepts(selection) != true {
            current = nil
            working = false
            client.stop = nil
            client.reply(MacReply(error:"Codex 模型或推理强度不可用，请刷新后重选。"),400)
            return
        }
        status = "正在转发至 " + (selection.map { $0.model + " · " + $0.effort } ?? route.title)
        client.progress(status)
        let request = Task { [self] in
            try await route.generate(text,history:prior,codex:selection,stop:signal) { [weak self] detail in
                guard let self, self.current === signal, !signal.stopped else { return }
                self.status = detail
                client.progress(detail)
            }
        }
        Task {
            let timer = Task {
                let start = ContinuousClock.now
                while !Task.isCancelled {
                    do { try await Task.sleep(for:.milliseconds(200)) } catch { return }
                    if signal.stopped || start.duration(to:.now) > .seconds(240) {
                        request.cancel()
                        return
                    }
                }
            }
            defer {
                timer.cancel()
                current = nil
                working = false
                client.stop = nil
            }
            do {
                let answer = try await request.value
                try signal.check()
                status = route.title + " · 转发完成"
                client.reply(MacReply(model:route.id,text:answer))
            } catch {
                let detail = request.isCancelled ? "转发超时，请稍后重试。" : error.localizedDescription
                status = signal.stopped ? "已停止转发" : detail
                client.reply(MacReply(error:status),502)
            }
        }
    }

    func start() {
        guard listener == nil, !starting else { return }
        addresses = LAN.addresses()
        if !addresses.contains(ip) { ip = addresses.first ?? "" }
        guard !ip.isEmpty else { problem = "请连接使用私有 IPv4 地址的无线或有线局域网。"; return }
        starting = true
        problem = nil
        Task { [self] in
            do {
                let (identity, fingerprint) = try await Task.detached { try LAN.identity() }.value
                guard let local = sec_identity_create(identity) else { throw LocalFailure("无法加载 TLS 身份") }
                pin = fingerprint
                let tls = NWProtocolTLS.Options()
                sec_protocol_options_set_local_identity(tls.securityProtocolOptions,local)
                sec_protocol_options_set_min_tls_protocol_version(tls.securityProtocolOptions,.TLSv12)
                let params = NWParameters(tls:tls,tcp:NWProtocolTCP.Options())
                params.requiredLocalEndpoint = .hostPort(host:NWEndpoint.Host(ip),port:NWEndpoint.Port(rawValue:port)!)
                let server = try NWListener(using:params)
                listener = server
                server.stateUpdateHandler = { [weak self, weak server] state in
                    MainActor.assumeIsolated {
                        guard let self, let server, self.listener === server else { return }
                        switch state {
                        case .ready:
                            self.starting = false
                            self.running = true
                            if self.peer == nil { self.renew() }
                        case .failed(let error), .waiting(let error):
                            self.problem = error.localizedDescription
                            self.shutdown()
                        default: break
                        }
                    }
                }
                server.newConnectionHandler = { [weak self,weak server] connection in
                    MainActor.assumeIsolated {
                        guard let self, let server, self.listener === server, self.clients.count < 12,
                              case let .hostPort(host,_) = connection.endpoint, LANAddress(host) else {
                            connection.cancel(); return
                        }
                        let id = UUID()
                        let client = LANRequest(connection)
                        self.clients[id] = client
                        client.finished = { [weak self] in self?.clients[id] = nil }
                        client.route = { [weak self,weak client] path,auth,request in
                            guard let self, let client else { return }
                            self.handle(client,path,auth,request)
                        }
                        client.start()
                    }
                }
                server.start(queue:.main)
            } catch { problem = error.localizedDescription; shutdown() }
        }
    }

    func renew() {
        guard running else { return }
        let code = LAN.secret()
        let ticket = MacTicket(address:MacAddress(host:ip,port:port,pin:pin),code:code,version:1)
        let filter = CIFilter.qrCodeGenerator()
        filter.message = (try? JSONEncoder().encode(ticket)) ?? Data()
        filter.correctionLevel = "M"
        guard let image = filter.outputImage?.transformed(by:CGAffineTransform(scaleX:6,y:6)),
              let cg = CIContext().createCGImage(image,from:image.extent) else { problem = "配对码生成失败"; return }
        pairCode = code
        qr = NSImage(cgImage:cg,size:NSSize(width:cg.width,height:cg.height))
        expires = Date().addingTimeInterval(300)
        Task { [weak self] in
            try? await Task.sleep(for:.seconds(300))
            if self?.pairCode == code { self?.pairCode = nil; self?.qr = nil }
        }
    }

    func revoke() {
        for request in requests.values { request.client.stop?.stop() }
        requests.removeAll()
        peer = nil
        qr = nil
        pairCode = nil
        for client in Array(clients.values) { client.close() }
    }

    func shutdown() {
        for request in requests.values { request.client.stop?.stop() }
        requests.removeAll()
        listener?.cancel()
        listener = nil
        running = false
        starting = false
        qr = nil
        pairCode = nil
        for client in Array(clients.values) { client.close() }
    }

    private func replyWithModels(_ client: LANRequest, token: String? = nil, refresh: Bool = false) {
        Task {
            if relays.contains(.codex) && (refresh || codexCatalog == nil || queryingCodex) {
                await refreshCodex()
            }
            var reply = MacReply(name:name,token:token,models:shared)
            if relays.contains(.codex) { reply.catalogNotice = codexProblem }
            client.reply(reply)
        }
    }

    private func handle(_ client: LANRequest, _ path: String, _ auth: String, _ request: MacCall) {
        if path == "/pair" {
            guard let code = pairCode, Date() < expires, auth == code else {
                client.reply(MacReply(error:"配对码已过期或已使用，请刷新后重扫。"),403); return
            }
            let token = LAN.secret()
            for request in requests.values { request.client.stop?.stop() }
            requests.removeAll()
            peer = MacAddress.fingerprint(Data(token.utf8))
            pairCode = nil
            qr = nil
            replyWithModels(client,token:token)
            return
        }
        guard let peer, peer == MacAddress.fingerprint(Data(auth.utf8)) else {
            client.reply(MacReply(error:"配对已失效，请重新扫码。"),401); return
        }
        switch path {
        case "/models": replyWithModels(client,refresh:request.refreshCodex == true)
        case "/result", "/cancel":
            guard let id = request.requestID, let retained = requests[id], retained.owner == peer else {
                client.reply(MacReply(error:"Mac 上的请求已失效，请重新发起。"),404); return
            }
            if path == "/cancel" {
                retained.client.stop?.stop()
                client.reply(MacReply(requestID:id,pending:false))
            } else { client.reply(retained.client.snapshot(model:retained.call.model)) }
        case "/generate":
            guard let id = request.model,
                  let text = request.prompt, !text.isEmpty else {
                client.reply(MacReply(error:"模型不可用，请刷新 Mac 模型列表。"),404); return
            }
            if let id = request.requestID {
                requests = requests.filter { Date().timeIntervalSince($0.value.created) < 1800 || $0.value.client.completedReply == nil }
                if let retained = requests[id] {
                    guard retained.owner == peer, retained.call == request else {
                        client.reply(MacReply(error:"请求标识已被使用。"),409); return
                    }
                    client.reply(retained.client.snapshot(model:request.model))
                    return
                }
                while requests.count >= 8, let oldest = requests.filter({$0.value.client.completedReply != nil}).min(by:{$0.value.created < $1.value.created}) {
                    requests[oldest.key] = nil
                }
                guard requests.count < 8 else { client.reply(MacReply(error:"Mac 请求队列已满。"),409); return }
                client.retainedRequestID = id
                requests[id] = RetainedRequest(owner:peer,call:request,client:client,created:Date())
            }
            let prior = (request.history ?? []).suffix(4).compactMap { pair -> Exchange? in
                pair.count == 2 ? Exchange(question:pair[0],answer:pair[1]) : nil
            }
            if request.stream == true { client.beginStream() }
            if let route = CloudRoute(rawValue:id) {
                forward(route,text,prior:prior,codex:request.codex,client:client)
            } else if !privateIDs.contains(id), let model = models.first(where:{$0.id == id}) {
                generate(model,text,exchanges:prior,client:client)
            } else {
                client.reply(MacReply(error:"模型不可用，请刷新 Mac 模型列表。"),404)
            }
        default: client.reply(MacReply(error:"未知接口"),404)
        }
    }
}

private func LANAddress(_ host: NWEndpoint.Host) -> Bool {
    guard case .ipv4(let value) = host else { return false }
    return MacAddress.isLAN(value.rawValue.map { String($0) }.joined(separator:"."))
}
