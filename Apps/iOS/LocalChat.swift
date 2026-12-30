import SwiftUI
import UIKit
#if DEBUG
import os

/// Only recorded for the built-in test prompts. Peak values span a process
/// launch, including model initialization and all previous prompts in the run.
struct BenchmarkResources: Codable {
    let footprint: UInt64
    let peakFootprint: Int64
    let resident: UInt64
    let residentPeak: UInt64
    let available: UInt64
    let thermal: Int

    static func read() -> Self? {
        var info = task_vm_info_data_t()
        let size = MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<integer_t>.stride
        var count = mach_msg_type_number_t(size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: size) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return nil }
        return Self(footprint: info.phys_footprint, peakFootprint: info.ledger_phys_footprint_peak,
                    resident: info.resident_size, residentPeak: info.resident_size_peak,
                    available: UInt64(os_proc_available_memory()),
                    thermal: ProcessInfo.processInfo.thermalState.rawValue)
    }
}
#endif

struct TurnActivity: Codable, Equatable {
    enum Outcome: String, Codable { case completed, stopped, failed }
    struct Step: Codable, Equatable {
        let title: String
        let offset: TimeInterval
    }
    var steps = [Step]()
    var duration: TimeInterval?
    var outcome: Outcome?

    mutating func append(_ title: String, at offset: TimeInterval) {
        guard outcome == nil, steps.last?.title != title else { return }
        // Keep history bounded even for a long sequence of tool retries.
        if steps.count >= 64 { steps.removeFirst() }
        steps.append(Step(title:title,offset:max(0,offset)))
    }
}

struct Message: Codable, Identifiable {
    var id = UUID()
    let question: String
    let model: String
    var imageIDs: [UUID]?
    var contextQuestion: String {
        guard imageIDs?.isEmpty == false else { return question }
        return "[图片未随历史发送] " + question
    }
    var answer = ""
    var note = ""
    var activity: TurnActivity?
    var usage: TokenUsage?
    #if DEBUG
    var resources: BenchmarkResources?
    #endif
}

#if DEBUG
struct LocalAgentMeasurement: Codable {
    let model: String
    let file: String
    let backend: String
    let threads: Int
    let context: Int
    let temperature: Float
    let usage: TokenUsage
    let cutShort: Bool
    let answer: String
}
#endif

struct Conversation: Codable, Identifiable {
    var id = UUID()
    var updated = Date()
    var messages = [Message]()
    var coding: Bool? = false
    var title: String {
        guard let first = messages.first else { return "新对话" }
        return first.question.isEmpty && first.imageIDs?.isEmpty == false ? "图片对话" : String(first.question.prefix(38))
    }
}

@MainActor
final class LocalChat: ObservableObject {
    @Published private(set) var choice: ModelChoice = .unselected {
        didSet { UserDefaults.standard.set(try? JSONEncoder().encode(choice), forKey:"modelChoice") }
    }
    @Published private(set) var profiles: [APIProfile] = [] {
        didSet { UserDefaults.standard.set(try? JSONEncoder().encode(profiles), forKey:"apiProfiles") }
    }

    @Published var pairedMac = PairedMac.saved {
        didSet {
            UserDefaults.standard.set(pairedMac.flatMap { try? JSONEncoder().encode($0) }, forKey:"pairedMac")
            if case .mac(let id) = choice, pairedMac?.models.contains(where: { $0.id == id }) != true {
                choice = .unselected
            }
        }
    }

    var activeLabel: String {
        switch choice {
        case .mac("relay:codex"): return pairedMac?.codexTitle ?? "Codex"
        case .mac(let id): return pairedMac?.models.first { $0.id == id }?.name ?? "Mac 模型不可用"
        case .local(let id): return model?.id == id ? modelName : "本地模型不可用"
        case .api(let id): return profiles.first { $0.id == id }?.label ?? "接口不可用"
        case .unselected: return "选择模型"
        }
    }
    var destination: String {
        switch choice {
        case .mac(let id):
            return pairedMac?.models.first { $0.id == id }?.relayDetail ?? ("Mac · " + (pairedMac?.name ?? "未连接"))
        case .local: return "本机推理"
        case .api(let id): return profiles.first { $0.id == id }?.host ?? "请检查接口"
        case .unselected: return "请先选择模型"
        }
    }
    func choose(_ next: ModelChoice) {
        guard !busy else { return }
        if case .mac(let id) = next, pairedMac?.models.contains(where: { $0.id == id }) != true {
            error = "请刷新 Mac 模型列表。"; return
        }
        if case .local(let id) = next {
            guard let installed = inventory.models.first(where: { $0.id == id }) else {
                error = "本地模型不可用，请重新扫描。"; return
            }
            select(installed)
        } else if choice.isLocal { releaseResources() }
        choice = next
    }
    func saveProfile(_ profile: APIProfile, key: String) throws {
        guard !busy else { throw LocalFailure("请等待当前任务结束。") }
        _ = try profile.request(messages:[], key:key)
        try APIKeyStore.write(key, for:profile.id)
        profiles = profiles.filter { $0.id != profile.id } + [profile]
        choose(.api(profile.id))
    }
    func deleteProfile(_ id: UUID) throws {
        guard !busy else { throw LocalFailure("请等待当前任务结束。") }
        try APIKeyStore.write("", for:id)
        profiles.removeAll { $0.id == id }
        if choice == .api(id) { choice = .unselected }
    }

    @Published var inventory = Inventory()
    @Published var selected: String? {
        didSet { if selected != oldValue { memory = MemoryPolicy() } }
    }
    @Published var error: String?
    @Published var draft = ""
    @Published var draftImages: [ChatPhoto] = []
    var acceptsImages: Bool {
        if case .api = choice { return true }
        return false
    }
    @Published var conversation = Conversation()
    @Published var history = [Conversation]()
    @Published var sampling = Sampling() {
        didSet {
            if sampling.mode != oldValue.mode || sampling.cacheMiB != oldValue.cacheMiB {
                memory = MemoryPolicy()
            }
            let prefs = UserDefaults.standard
            prefs.set(sampling.mode.rawValue, forKey: "mode")
            prefs.set(sampling.context, forKey: "context")
            prefs.set(sampling.maxReply, forKey: "maxReply")
            prefs.set(sampling.temperature, forKey: "temperature")
            prefs.set(sampling.threads, forKey: "threads")
            prefs.set(sampling.cacheMiB, forKey: "cacheMiB")
            #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
            prefs.set(sampling.useMTP, forKey: "useMTP")
            #if QWEN_IOS_FAST
            prefs.set(sampling.mtpDepth, forKey: "mtpDepth")
            #endif
            #endif
        }
    }
    @Published var sourceRevision = 0
    @Published var phase: String?
    var startedAt = Date()
    @Published var importing = false
    @Published var scanning = false
    @Published var transfer: String?
    @Published var fraction = 0.0
    @Published var transferStatus = ""
    @Published private var memory = MemoryPolicy()
    private var unloading: Task<Void, Never>?
    let catalog: [ModelSpec]
    private let engine: any InferenceBackend
    #if DEBUG
    private var localAgentMeasurements = [LocalAgentMeasurement]()
    #endif
    private var signal: StopSignal?
    private var relayTask: Task<Void,Never>?
    private var codingRuntime: PiRuntime?
    private var backgroundTask: UIBackgroundTaskIdentifier = .invalid
    private var needsForegroundSave = false
    var workspace: CodingWorkspace? { try? CodingWorkspace(id: conversation.id) }
    #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
    private var previewUpdates = 0
    #endif
    private var download: Task<Void, Never>?
    private var historyFile: URL {
        URL.applicationSupportDirectory.appendingPathComponent("sessions.json")
    }
    @Published private var appSignal: StopSignal?
    var busy: Bool { appSignal != nil || phase != nil || importing || scanning || transfer != nil }
    var memoryNotice: String? { memory.notice(for: selected) }
    var model: Installed? { inventory.models.first { $0.id == selected } }
    var modelName: String {
        guard let model else { return catalog.first?.title ?? "Qwen4-35B-A3B" }
        return spec(for: model)?.title ?? model.title
    }
    func spec(for model: Installed) -> ModelSpec? {
        catalog.first { $0.files.first?.name == model.id && $0.size == model.bytes }
    }

    var availableModes: [ComputeMode] {
        guard let model else { return [.cpu] }
        #if targetEnvironment(simulator)
        if spec(for: model)?.id == "qwen4", model.metadata.fileType == 24 { return [.cpu, .repack] }
        return [.cpu]
        #else
        if model.metadata.architecture != "qwen4exp" { return model.isLarge ? [.cpu] : [.cpu, .metal] }
        if spec(for: model)?.id == "qwen4", model.metadata.fileType == 24 { return ComputeMode.allCases }
        return [.cpu, .metal, .cache]
        #endif
    }

    func resolvedMode(_ requested: ComputeMode) -> ComputeMode {
        if availableModes.contains(requested) { return requested }
        return requested.usesMetal && availableModes.contains(.metal) ? .metal : .cpu
    }

    #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
    private func supportsMTP(_ settings: Sampling) -> Bool {
        settings.temperature == 0 && settings.mode == .repack &&
            model?.metadata.architecture == "qwen4exp" && availableModes.contains(.repack)
    }

    var mtpAvailable: Bool { memoryNotice == nil && supportsMTP(sampling) }
    #endif

    init(backend: any InferenceBackend = InferenceComposition.localBackend()) {
        self.engine = backend
        let prefs = UserDefaults.standard
        // Migrate the former implicit 1K default once. Keep customized limits.
        if !prefs.bool(forKey: "expandedContextDefault") {
            if prefs.integer(forKey: "context") == 1024 { prefs.removeObject(forKey: "context") }
            prefs.set(true, forKey: "expandedContextDefault")
        }
        prefs.register(defaults: ["context": Sampling.defaults.context, "maxReply": 128, "temperature": 0.7, "threads": Sampling.defaults.threads])
        var preferences = Sampling(context: prefs.integer(forKey: "context"), maxReply: prefs.integer(forKey: "maxReply"),
                            temperature: prefs.float(forKey: "temperature"), threads: prefs.integer(forKey: "threads"))
        preferences.mode = ComputeMode(rawValue: prefs.string(forKey: "mode") ?? "") ?? Sampling.defaults.mode
        preferences.threads = min(Sampling.maxThreads, max(1, preferences.threads))
        if prefs.integer(forKey: "cacheMiB") == 2048 { preferences.cacheMiB = 2048 }
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        preferences.useMTP = prefs.bool(forKey: "useMTP")
        #if QWEN_IOS_FAST
        if (1...3).contains(prefs.integer(forKey: "mtpDepth")) { preferences.mtpDepth = prefs.integer(forKey: "mtpDepth") }
        #endif
        #endif
        if let data = prefs.data(forKey:"apiProfiles") {
            profiles = (try? JSONDecoder().decode([APIProfile].self,from:data)) ?? []
        }
        if let data = prefs.data(forKey:"modelChoice") {
            choice = (try? JSONDecoder().decode(ModelChoice.self,from:data)) ?? .unselected
        }
        sampling = preferences
        selected = prefs.string(forKey: "selected")
        let file = Bundle.main.url(forResource: "Weights", withExtension: "json")
        catalog = file.flatMap { try? Data(contentsOf: $0) }
            .flatMap { try? JSONDecoder().decode([ModelSpec].self, from: $0) } ?? []
        if let data = try? Data(contentsOf: historyFile) {
            history = (try? JSONDecoder().decode([Conversation].self, from: data)) ?? []
        }
        do { try FileManager.default.createDirectory(at:CodingWorkspace.library,withIntermediateDirectories:true) }
        catch { self.error = error.localizedDescription }
    }

    func persist() {
        do {
            let support = historyFile.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
            for item in history {
                let project = try CodingWorkspace(id: item.id)
                try JSONEncoder().encode(item).write(to: project.root.appendingPathComponent("conversation.json"), options: [.atomic, .completeFileProtection])
            }
            try JSONEncoder().encode(history).write(to: historyFile, options: [.atomic, .completeFileProtection])
            var file = historyFile
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try file.setResourceValues(values)
        } catch { self.error = "本机对话保存失败。\(error.localizedDescription)" }
    }

    func open(_ item: Conversation = Conversation()) {
        guard phase == nil else { return }

        conversation = item
        draft = ""
        draftImages = []
    }

    func erase(_ ids: IndexSet) {
        guard phase == nil else { return }
        do {
            for index in ids {
                let project = try CodingWorkspace(id: history[index].id)
                for file in [project.state, project.root.appendingPathComponent("conversation.json"), project.chatPhotos] where FileManager.default.fileExists(atPath: file.path) {
                    try FileManager.default.removeItem(at: file)
                }
            }
        } catch { self.error = error.localizedDescription; return }
        history.remove(atOffsets: ids)
        if !conversation.messages.isEmpty && !history.contains(where: { $0.id == conversation.id }) { open() }
        persist()
    }

    private func record() {
        conversation.updated = Date()
        history.removeAll { $0.id == conversation.id }
        history.insert(conversation, at: 0)
        persist()
    }

    func scan(prefer id: String? = nil) async {
        guard !busy else { return }
        scanning = true
        defer { scanning = false }
        do {
            let catalog = self.catalog
            let inventory = try await Task.detached(priority: .userInitiated) {
                try ModelFiles.scan(catalog: catalog)
            }.value
            self.inventory = inventory
            let desired: String?
            if case .local(let active) = choice { desired = active } else { desired = id ?? selected }
            let choice = inventory.models.first { $0.id == desired }
                ?? inventory.models.first { $0.metadata.architecture == "qwen4exp" }
                ?? inventory.models.first
            if self.choice.isLocal && choice?.id != desired { self.choice = .unselected }
            if selected != choice?.id {
                await engine.unload()
                selected = choice?.id
                UserDefaults.standard.set(selected, forKey: "selected")
            }
        } catch { self.error = error.localizedDescription }
    }

    func select(_ item: Installed) {
        guard !busy else { return }
        if item.id != selected {
            releaseResources()
            selected = item.id
            UserDefaults.standard.set(item.id, forKey: "selected")
        }
    }

    func remove(_ item: Installed) async {
        guard !busy else { return }
        importing = true
        await engine.unload()
        do {
            for path in item.urls { try FileManager.default.removeItem(at: path) }
        } catch { self.error = error.localizedDescription }
        importing = false
        await scan()
    }

    func receive(_ result: Result<[URL], Error>) {
        guard !busy else { return }
        switch result {
        case .failure(let failure): error = failure.localizedDescription
        case .success(let urls):
            importing = true
            Task {
                do {
                    let id = try await Task.detached(priority: .userInitiated) {
                        try ModelFiles.importFiles(urls)
                    }.value
                    importing = false
                    await scan(prefer: id)
                } catch {
                    importing = false
                    self.error = error.localizedDescription
                }
            }
        }
    }

    func fetch(_ spec: ModelSpec) {
        guard !busy else { return }
        transfer = spec.id
        transferStatus = "准备下载"
        fraction = 0
        UIApplication.shared.isIdleTimerDisabled = true
        download = Task { [self] in
            var success = false
            do {
                try await ModelDownload.fetch(spec, to: ModelFiles.directory) { [weak self] value, label in
                    Task { @MainActor [weak self] in
                        guard let self, self.transfer == spec.id else { return }
                        self.fraction = value
                        self.transferStatus = label
                    }
                }
                success = true
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
            transfer = nil
            download = nil
            UIApplication.shared.isIdleTimerDisabled = false
            await scan(prefer: success ? spec.files.first?.name : nil)
        }
    }

    func pause() { download?.cancel() }

    func clearDownload(_ spec: ModelSpec) async {
        guard !busy else { return }
        do {
            try ModelDownload.discardPartial(spec, in: ModelFiles.directory)
        } catch { self.error = error.localizedDescription }
        await scan()
    }

    // One entry per operation. Token and batch counters only update the live label.
    private func report(_ title: String, live: String? = nil) {
        guard let signal, !signal.stopped, let i = conversation.messages.indices.last else { return }
        phase = live ?? title
        if conversation.messages[i].activity?.steps.last?.title != title {
            var log = conversation.messages[i].activity ?? TurnActivity()
            log.append(title,at:Date().timeIntervalSince(startedAt))
            conversation.messages[i].activity = log
        }
    }

    private func finishActivity(_ outcome: TurnActivity.Outcome, at index: Int) {
        guard var log = conversation.messages[index].activity else { return }
        log.duration = max(0,Date().timeIntervalSince(startedAt))
        log.outcome = outcome
        conversation.messages[index].activity = log
    }

    private func publishPreview(_ text: String, count: Int, at index: Int) {
        #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
        previewUpdates += 1
        #endif
        conversation.messages[index].answer = text
        report("生成回复",live:"正在生成 · \(count) tokens")
    }

    func send(testSettings: Sampling? = nil) {
        let question = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (!question.isEmpty || !draftImages.isEmpty), !busy else { return }
        guard draftImages.isEmpty || (acceptsImages && testSettings == nil) else {
            error = "此模型只接收文字。请提取图片文字，或选择支持图片的视觉接口。"
            return
        }
        guard question.utf8.count <= ContextWindow.maxMessageBytes else { error = "输入太长，请分段提问。"; return }
        if testSettings == nil {
            if case .unselected = choice { error = "请在模型设置中选择模型。"; return }
            if case .local(let id) = choice, model?.id != id { error = "本地模型不可用，请在模型设置中重新选择。"; return }
            if !choice.isLocal || conversation.coding == true {
                sendWithProvider(question, via:choice)
                return
            }
        }
        guard let model else { return }
        let previous = conversation.messages.filter { !$0.answer.isEmpty }.map {
            Exchange(question: $0.contextQuestion, answer: $0.answer)
        }
        let stop = StopSignal()
        signal = stop
        let message = Message(question: question, model: modelName)
        let index = conversation.messages.count
        conversation.messages.append(message)
        draft = ""
        startedAt = Date()
        report("准备本机模型")
        beginTaskProtection()
        UIApplication.shared.isIdleTimerDisabled = true
        var requested = testSettings ?? sampling
        requested.mode = resolvedMode(requested.mode)
        requested = memory.prepare(requested, modelID: model.id, benchmark: testSettings != nil)
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        // A memory warning can force CPU mode. Keep the user's preference
        // but only enable prediction on an eligible request.
        requested.useMTP = requested.useMTP && supportsMTP(requested)
        #endif
        let settings = requested
        #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
        previewUpdates = 0
        #endif
        #if QWEN_COALESCED_PREVIEWS && (targetEnvironment(simulator) || QWEN_IOS_FAST)
        let preview = ReplyPreview { [weak self] text, count in
            guard let self, self.signal === stop, !stop.stopped else { return }
            self.publishPreview(text, count: count, at: index)
        }
        #endif
        Task {
            // A quick retry must wait for the previous model to be unmapped.
            await unloading?.value
            do {
                let output = try await engine.generate(url: model.url, architecture: model.metadata.architecture,
                                                       history: previous, question: question,
                                                       sampling: settings, stop: stop) { [weak self] event in
                    #if QWEN_COALESCED_PREVIEWS && (targetEnvironment(simulator) || QWEN_IOS_FAST)
                    if case let .output(text, count) = event {
                        preview.submit(text, count: count)
                        return
                    }
                    #endif
                    Task { @MainActor [weak self] in
                        guard let self, self.signal === stop, !stop.stopped else { return }
                        switch event {
                        case .loading: self.report("准备本机模型")
                        case let .reading(n, total): self.report("处理输入 · \(total) tokens",live:"处理输入 · \(n) / \(total) tokens")
                        case let .output(text, count):
                            self.publishPreview(text, count: count, at: index)
                        }
                    }
                }
                #if QWEN_COALESCED_PREVIEWS && (targetEnvironment(simulator) || QWEN_IOS_FAST)
                preview.finish()
                #endif
                conversation.messages[index].answer = output.text
                conversation.messages[index].usage = output.usage
                #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
                if testSettings != nil { conversation.messages[index].usage?.testPreviewUpdates = previewUpdates }
                #endif
                var note = "输入 \(output.usage.input) · 输出 \(output.count)"
                if let speed = output.usage.decodeRate { note += String(format: " · %.1f tok/s", speed) }
                if output.cutShort { note += " · 达到回复上限" }
                if output.omittedTurns > 0 { note += " · 已省略较早对话" }
                conversation.messages[index].note = note
                finishActivity(.completed,at:index)
            } catch is CancellationError {
                #if QWEN_COALESCED_PREVIEWS && (targetEnvironment(simulator) || QWEN_IOS_FAST)
                if let last = preview.finish() { conversation.messages[index].answer = last }
                #endif
                conversation.messages[index].note = "已停止"
                finishActivity(.stopped,at:index)
            } catch {
                #if QWEN_COALESCED_PREVIEWS && (targetEnvironment(simulator) || QWEN_IOS_FAST)
                if let last = preview.finish() { conversation.messages[index].answer = last }
                #endif
                conversation.messages[index].note = error.localizedDescription
                finishActivity(.failed,at:index)
                memory.release(memoryWarning: false)
                await engine.unload()
            }
            signal = nil
            phase = nil
            UIApplication.shared.isIdleTimerDisabled = false
            endTaskProtection()
            if testSettings == nil { saveTurn() }
        }
    }

    private func infer(_ prompt: String, via route: ModelChoice, previous: [Message], stop: StopSignal, images: [Data] = []) async throws -> String {
        try stop.check()
        #if DEBUG
        if ProcessInfo.processInfo.environment["QWEN_LOCAL_AGENT_ONLY"] == "1", !route.isLocal {
            throw LocalFailure("本轮测试仅允许本地模型，禁止远程推理。")
        }
        #endif
        switch route {
        case .mac(let id):
            guard let mac = pairedMac else { throw LocalFailure("请先扫码连接 Mac。") }
            if signal === stop { report("连接 Mac · " + mac.name) }
            let body = MacCall(model:id,prompt:prompt,history:previous.suffix(4).map { [$0.contextQuestion,$0.answer] },stream:true,
                               codex:id == "relay:codex" ? mac.codexOverride : nil)
            let client = MacClient(mac.address, canResume: { UIApplication.shared.applicationState == .active })
            let reply = try await client.send(.generate,token:APIKeyStore.read(mac.id),body:body) { [weak self] progress,delta in
                guard let self, self.signal === stop, !stop.stopped else { return }
                let title: String
                if progress.hasPrefix("处理输入") { title = "Mac 处理输入" }
                else if progress.hasPrefix("已生成") { title = self.conversation.coding == true ? "Mac 生成代码" : "Mac 生成回复" }
                else { title = String(progress.prefix(160)) }
                self.report(title,live:"Mac · " + String(progress.prefix(160)))
                if let delta, self.conversation.coding != true, let index = self.conversation.messages.indices.last {
                    self.conversation.messages[index].answer += delta
                }
            }
            try stop.check()
            guard reply.model == id, let text = reply.text, !text.isEmpty else { throw LocalFailure("Mac 返回结果异常。") }
            return text
        case .api(let id):
            guard let profile = profiles.first(where: { $0.id == id }) else { throw LocalFailure("接口已删除，请重新选择。") }
            var messages = previous.flatMap { [
                ["role":"user", "content":$0.contextQuestion],
                ["role":"assistant", "content":$0.answer]
            ] }
            messages.append(["role":"user","content":prompt])
            if signal === stop { report("等待 " + profile.host + " 回复") }
            let response = try await profile.generate(messages:messages, images:images)
            if signal === stop { report("收到模型回复") }
            return response
        case .local(let id):
            guard let model, model.id == id else { throw LocalFailure("请重新选择本地模型。") }
            await unloading?.value
            var request = sampling
            request.maxReply = 1536
            request.mode = resolvedMode(request.mode)
            request = memory.prepare(request,modelID:id)
            let result = try await engine.generate(url:model.url, architecture:model.metadata.architecture,
                history:[],question:prompt,sampling:request,stop:stop) { [weak self] event in
                Task { @MainActor [weak self] in
                    guard let self, self.signal === stop, !stop.stopped else { return }
                    switch event {
                    case .loading: self.report("准备本机模型")
                    case let .reading(n,total): self.report("处理项目 · \(total) tokens",live:"处理项目 · \(n) / \(total) tokens")
                    case let .output(_,n): self.report("本机生成代码",live:"本机生成代码 · \(n) tokens")
                    }
                }
            }
            #if DEBUG
            if ProcessInfo.processInfo.environment["QWEN_LOCAL_AGENT_ONLY"] == "1" {
                localAgentMeasurements.append(LocalAgentMeasurement(model: modelName, file: model.id,
                    backend: request.mode.rawValue, threads: request.threads, context: request.context,
                    temperature: request.temperature, usage: result.usage, cutShort: result.cutShort, answer: result.text))
                try JSONEncoder().encode(localAgentMeasurements).write(
                    to: URL.cachesDirectory.appendingPathComponent("LocalAgentCalls.json"), options: .atomic)
            }
            #endif
            guard !result.cutShort else { throw LocalFailure("本地生成已达上限，请拆分需求。") }
            return result.text
        case .unselected: throw LocalFailure("请先选择模型。")
        }
    }

    private func sendWithProvider(_ question: String, via route: ModelChoice) {
        let project: CodingWorkspace
        let photos = draftImages
        do {
            project = try CodingWorkspace(id: conversation.id)
            try project.saveChatPhotos(photos)
        } catch { self.error = error.localizedDescription; return }
        let stop = StopSignal()
        signal = stop
        let index = conversation.messages.count
        let label = activeLabel
        conversation.messages.append(Message(question: question, model: label,
                                             imageIDs: photos.isEmpty ? nil : photos.map(\.id)))
        draft = ""
        draftImages = []
        startedAt = Date()
        report(conversation.coding == true ? "准备应用项目" : "准备对话上下文")
        record()
        beginTaskProtection()
        UIApplication.shared.isIdleTimerDisabled = true
        relayTask = Task { [self] in
            var outcome = TurnActivity.Outcome.completed
            defer {
                finishActivity(outcome,at:index)
                relayTask = nil; codingRuntime = nil; signal = nil; phase = nil
                UIApplication.shared.isIdleTimerDisabled = false
                endTaskProtection()
                saveTurn()
            }
            do {
                if conversation.coding != true {
                    let previous = Array(conversation.messages.dropLast().filter { !$0.answer.isEmpty }.suffix(4))
                    if !previous.isEmpty { report("载入最近 \(previous.count) 轮对话") }
                    let answer = try await infer(question, via:route, previous:previous, stop:stop, images:photos.map(\.jpeg))
                    try stop.check()
                    conversation.messages[index].answer = answer
                    return
                }
                let runtime = PiRuntime()
                codingRuntime = runtime
                let text = try await runtime.run(question: question, workspace: project,
                    conversationRequests: conversation.messages.prefix(index).map(\.question), stop: stop,
                    status: { [weak self] text in self?.report(text) },
                    onWrite: { [weak self] in self?.sourceRevision += 1 },
                    infer: { [self] prompt in
                        try stop.check()
                        let result = try await infer(prompt, via:route, previous:[], stop:stop, images:photos.map(\.jpeg))
                        try stop.check()
                        return result
                    })
                conversation.messages[index].answer = text
                if (try? project.app().game) == true {
                    conversation.messages[index].note = "JavaScript 游戏项目 · 玩法自检通过"
                } else {
                    conversation.messages[index].note = (try? project.app().native) == true ? "SwiftUI · main.js" : "已保存到当前对话项目 · \(project.htmlFiles.count) 个 HTML 页面"
                }
            } catch {
                outcome = stop.stopped ? .stopped : .failed
                conversation.messages[index].note = stop.stopped ? "已停止" : error.localizedDescription
            }
        }
    }

    #if DEBUG
    /// Each sample starts with an empty chat, while retaining the model after
    /// the first request. Only built-in test prompts go to this temporary file.
    func benchmark() async {
        guard let model, !busy else { return }
        let env = ProcessInfo.processInfo.environment
        let mode = ComputeMode(rawValue: env["QWEN_MODE"] ?? "") ?? .cpu
        let threads = min(Sampling.maxThreads, max(1, Int(env["QWEN_THREADS"] ?? "") ?? 4))
        let coder = env["QWEN_BENCH_SUITE"] == "coder15"
        let reply = min(coder ? 1536 : 512, max(2, Int(env["QWEN_TOKENS"] ?? "") ?? 64))
        let cache = env["QWEN_CACHE_MIB"] == "2048" ? 2048 : 768
        var settings = Sampling(mode: mode, context: coder ? 2048 : 1024, maxReply: reply, temperature: 0,
                                threads: threads, cacheMiB: cache)
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        let code = env["QWEN_BENCH_SUITE"] == "code"
        let questions = coder ? BenchmarkPrompts.coderQuestions : (code ? BenchmarkPrompts.codeQuestions : BenchmarkPrompts.questions)
        settings.testSeed = 7319
        if env["QWEN_BENCH_CHAT"] == "1" { settings.temperature = 0.7 }
        settings.useMTP = env["QWEN_BENCH_MTP"] == "1"
        #else
        let questions = coder ? BenchmarkPrompts.coderQuestions : BenchmarkPrompts.questions
        #endif
        let path = URL.cachesDirectory.appendingPathComponent("QwenBench.json")
        var measurements = [Message]()
        try? Data("[]".utf8).write(to: path, options: .atomic)
        for question in questions {
            guard !Task.isCancelled, !busy, self.model?.id == model.id else { break }
            open()
            draft = question
            send(testSettings: settings)
            while phase != nil {
                do { try await Task.sleep(for: .milliseconds(50)) } catch { stop(); return }
            }
            guard let message = conversation.messages.last else { break }
            var measurement = message
            let detail = mode == .cache ? " \(cache) MiB" : ""
            measurement.note = resolvedMode(mode).title + detail + " · " + String(threads) + " 线程 · " + message.note
            #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
            measurement.note += " · 温度 " + String(settings.temperature) + " · 种子 7319"
            if code { measurement.note += " · 编程题" }
            if let proposed = message.usage?.mtpProposed, let accepted = message.usage?.mtpAccepted {
                measurement.note += " · MTP 命中 \(accepted)/\(proposed)"
            }
            #endif
            measurement.resources = BenchmarkResources.read()
            measurements.append(measurement)
            try? JSONEncoder().encode(measurements).write(to: path, options: .atomic)
            if message.usage == nil || ProcessInfo.processInfo.thermalState == .critical { break }
        }
    }
    #endif

    func stop() {
        signal?.stop()
        codingRuntime?.cancel()
        relayTask?.cancel()
        if phase != nil { phase = "正在停止" }
    }

    func restoreMemorySettings() {
        guard !busy else { return }
        memory = MemoryPolicy()
    }

    func appReply(_ prompt: String, model: ModelChoice) async throws -> String {
        guard !busy, model == choice else { throw LocalFailure("模型已切换或正在使用，请重试") }
        let stop = StopSignal()
        appSignal = stop
        beginTaskProtection()
        defer { appSignal = nil; endTaskProtection() }
        return try await withTaskCancellationHandler {
            let reply = try await infer(prompt, via: model, previous: [], stop: stop)
            try stop.check()
            return reply
        } onCancel: { stop.stop() }
    }

    func releaseResources(memoryWarning: Bool = false) {
        if memoryWarning, (signal != nil || appSignal != nil), !choice.isLocal {
            // Free an idle phone model without cancelling remote generation.
            memory.release(memoryWarning: true)
            unloadIdleModel()
            return
        }
        appSignal?.stop()
        stop()
        pause()
        memory.release(memoryWarning: memoryWarning)
        if memoryWarning {
            if let memoryNotice {
                error = "系统内存紧张，正在释放模型。下次提问起\(memoryNotice)。原设置已保留，可在输入框下方恢复。"
            } else if transfer != nil {
                error = "系统内存紧张，正在暂停下载。稍后可继续下载。"
            } else {
                error = "系统内存紧张，正在释放资源。请稍后再试。"
            }
        }
        unloadIdleModel()
    }

    private func unloadIdleModel() {
        guard unloading == nil else { return }
        unloading = Task {
            await engine.unload()
            unloading = nil
        }
    }

    private func beginTaskProtection() {
        guard backgroundTask == .invalid else { return }
        backgroundTask = UIApplication.shared.beginBackgroundTask(withName: "Nuvex generation") { [weak self] in
            // Expiration lets iOS suspend us; it must not mean user cancellation.
            self?.needsForegroundSave = true
            self?.endTaskProtection()
        }
    }

    private func endTaskProtection() {
        guard backgroundTask != .invalid else { return }
        let task = backgroundTask
        backgroundTask = .invalid
        UIApplication.shared.endBackgroundTask(task)
    }

    private func saveTurn() {
        guard UIApplication.shared.applicationState == .active else { needsForegroundSave = true; return }
        needsForegroundSave = false
        record()
    }

    func sceneChanged(_ state: ScenePhase) {
        switch state {
        case .inactive:
            if choice.isLocal { signal?.pause(); appSignal?.pause() }
            if signal != nil { saveTurn() }
        case .background:
            needsForegroundSave = signal != nil || needsForegroundSave
            if signal != nil || appSignal != nil { beginTaskProtection() }
            else { unloadIdleModel() }
        case .active:
            signal?.resume(); appSignal?.resume()
            if needsForegroundSave { saveTurn() }
            if signal != nil || appSignal != nil { endTaskProtection(); beginTaskProtection() }
        @unknown default: break
        }
    }
}
