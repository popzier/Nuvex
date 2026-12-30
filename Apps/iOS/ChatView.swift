import SwiftUI

struct ChatView: View {
    @EnvironmentObject var chat: LocalChat
    @Binding var creating: Bool
    @Binding var idea: String
    @Binding var ideaImages: [ChatPhoto]
    let create: (NewAppStart) -> Void
    let settings: (() -> Void)?
    let showCreationHistory: () -> Void

    init(creating: Binding<Bool> = .constant(false), idea: Binding<String> = .constant(""),
         ideaImages: Binding<[ChatPhoto]> = .constant([]),
         create: @escaping (NewAppStart) -> Void = { _ in }, settings: (() -> Void)? = nil,
         showCreationHistory: @escaping () -> Void = {}) {
        _creating = creating
        _idea = idea
        _ideaImages = ideaImages
        self.create = create
        self.settings = settings
        self.showCreationHistory = showCreationHistory
    }

    @State private var panel: Panel?
    @FocusState private var typing: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var launched = false
    @State private var preparingPhotos = false

    var body: some View {
        VStack(spacing: 0) {
            header
            if creating || chat.conversation.messages.isEmpty { starters }
            else { thread }
            composer
        }
        .background(Color.pageBackground.ignoresSafeArea())
        .foregroundStyle(Color.conversationText)
        .onDisappear { typing = false }
        .tint(.conversationAccent)
        .sheet(item: $panel) { panel in
            switch panel {
            case .models: ModelSheet()
            case .settings: SettingsSheet().presentationDetents([.medium, .large])
            case .history: HistorySheet()
            case .project: HTMLProjectSheet()
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
            if settings == nil { chat.releaseResources(memoryWarning: true) }
        }
        .task {
            guard !launched else { return }
            launched = true
            #if DEBUG
            if ProcessInfo.processInfo.environment["NUVEX_SCROLL_CHECK"] == "1" {
                // In-memory UI regression fixture. Never record or send these messages.
                var messages = (1...8).map { i in
                    var message = Message(question: "历史问题 \(i)", model: "滚动测试")
                    message.answer = Array(repeating: "这是用于验证滚动位置的历史内容。上滑查看时，新回复不应强制跳到底部。", count: 5).joined(separator: "\n\n")
                    return message
                }
                messages.append(Message(question: "最新问题", model: "滚动测试"))
                let fixture = Conversation(messages: messages, coding: false)
                chat.open(fixture)
                for i in 1...200 {
                    do { try await Task.sleep(for: .milliseconds(200)) } catch { return }
                    guard chat.conversation.id == fixture.id else { return }
                    chat.conversation.messages[8].answer += "实时回复第 \(i) 段。\n\n"
                }
                return
            }
            if ProcessInfo.processInfo.environment["QWEN_BENCH"] != nil || ProcessInfo.processInfo.environment["QWEN_PHONE_REGRESSION"] != nil || ProcessInfo.processInfo.environment["QWEN_TEST_MODEL"] != nil { await chat.scan() }
            if let id = ProcessInfo.processInfo.environment["QWEN_TEST_MODEL"] {
                guard let item = chat.inventory.models.first(where: { chat.spec(for: $0)?.id == id }) else {
                    chat.error = chat.inventory.problems.first ?? "没有找到指定的测试模型。"
                    return
                }
                chat.choose(.local(item.id))
            }
            if ProcessInfo.processInfo.environment["QWEN_LOCAL_AGENT_ONLY"] == "1" {
                chat.sampling.mode = .cpu
                chat.sampling.temperature = 0
                chat.sampling.threads = 4
            }
            #if QWEN_IOS_FAST
            if ProcessInfo.processInfo.environment["QWEN_CODER_DEFAULTS"] == "1" {
                chat.sampling.mode = .metal
                chat.sampling.context = 2048
                chat.sampling.maxReply = 768
                chat.sampling.threads = 4
                chat.sampling.temperature = 0
                chat.sampling.useMTP = false
            }
            if ProcessInfo.processInfo.environment["QWEN_PHONE_MTP_DEFAULTS"] == "1" {
                chat.sampling.mode = .repack
                chat.sampling.threads = 4
                chat.sampling.temperature = 0
                chat.sampling.useMTP = ProcessInfo.processInfo.environment["QWEN_PHONE_ENABLE_MTP"] != "0"
                chat.sampling.mtpDepth = min(3, max(1, Int(ProcessInfo.processInfo.environment["QWEN_PHONE_MAX_DRAFT"] ?? "") ?? 3))
            }
            if ProcessInfo.processInfo.environment["QWEN_PHONE_REGRESSION"] == "1", let model = chat.model {
                UIApplication.shared.isIdleTimerDisabled = true
                await PhoneMTPRegression.check(url: model.url)
                UIApplication.shared.isIdleTimerDisabled = false
                return
            }
            #endif
            if let mode = ProcessInfo.processInfo.environment["QWEN_NATIVE_SMOKE"] {
                await chat.nativeSmoke(mode)
                return
            }
            if ProcessInfo.processInfo.environment["QWEN_BENCH"] == "1" {
                await chat.benchmark()
                return
            }
            if let id = ProcessInfo.processInfo.environment["QWEN_AGENT_OPEN"],
               let saved = chat.history.first(where: { $0.id.uuidString == id }) {
                chat.open(saved)
                if let file = chat.workspace?.htmlFiles.first {
                    let result = await PreviewVerifier.check(file)
                    try? JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted]).write(to: URL.cachesDirectory.appendingPathComponent("CodingReopen.json"))
                }
                // A cold launch can finish the DOM probe before the window is
                // active. Present only after UIKit has attached the first frame.
                for _ in 0..<50 {
                    if UIApplication.shared.applicationState == .active { break }
                    try? await Task.sleep(for: .milliseconds(100))
                }
                try? await Task.sleep(for: .milliseconds(500))
                panel = .project
                return
            }
            if ProcessInfo.processInfo.environment["QWEN_AGENT_SMOKE"] == "1" {
                chat.open(Conversation(coding: true))
                chat.draft = "创建 index.html，只需要一个按钮，文字为点我，点击后在页面显示你好。使用 onclick，HTML 尽量简短。保存后结束。"
                chat.send()
                while chat.phase != nil { try? await Task.sleep(for: .milliseconds(100)) }
                let projectID = chat.conversation.id
                let firstNote = chat.conversation.messages.last?.note ?? ""
                let firstAnswer = chat.conversation.messages.last?.answer ?? ""
                let firstFile = try? chat.workspace?.file("index.html")
                let firstSaved = firstFile.map { FileManager.default.fileExists(atPath: $0.path) } ?? false
                chat.draft = "读取 index.html，把按钮文字从点我改成再点我，保留点击后显示你好的功能。保存后结束。"
                chat.send()
                while chat.phase != nil { try? await Task.sleep(for: .milliseconds(100)) }
                if let saved = chat.history.first(where: { $0.id == projectID }) {
                    chat.open()
                    chat.open(saved)
                }
                var result: [String:Any] = ["passed": false, "error": "没有生成 HTML 页面"]
                if let file = chat.workspace?.htmlFiles.first { result = await PreviewVerifier.check(file) }
                result["finalDOMPassed"] = result["passed"] as? Bool ?? false
                result["passed"] = firstSaved && (result["passed"] as? Bool ?? false)
                result["firstFileSaved"] = firstSaved
                result["firstNote"] = firstNote
                result["firstAnswer"] = firstAnswer
                result["id"] = projectID.uuidString
                result["provider"] = chat.activeLabel
                result["source"] = chat.choice.isLocal ? "local" : "remote"
                try? JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted]).write(to: URL.cachesDirectory.appendingPathComponent("CodingSmoke.json"))
                panel = .project
                return
            }
            if let prompt = ProcessInfo.processInfo.environment["QWEN_SMOKE_PROMPT"] {
                chat.draft = prompt
                chat.send()
            }
            if let target = ProcessInfo.processInfo.environment["QWEN_TEST_PANEL"] {
                panel = Panel(rawValue: target)
            }
            #endif
        }
        .alert("提示", isPresented: Binding(get: { panel == nil && chat.error != nil },
                                          set: { if !$0 { chat.error = nil } })) {
            Button("好") { chat.error = nil }
        } message: { Text(chat.error ?? "") }
    }

    private var header: some View {
        HStack(spacing: 12) {
            Button {
                typing = false
                if creating { showCreationHistory() } else { panel = .history }
            } label: {
                Image(systemName: "clock.arrow.circlepath").frame(width: 44, height: 44)
            }.accessibilityLabel(creating ? "创作历史" : "历史对话").disabled(chat.phase != nil)
            Spacer(minLength: 0)
            Picker("对话模式", selection: $creating) {
                Text("对话").tag(false)
                Text("创作").tag(true)
            }
            .pickerStyle(.segmented).frame(maxWidth: 220)
            .disabled(chat.phase != nil)
            .accessibilityIdentifier("chat.mode")
            Spacer(minLength: 0)
            Menu {
                Button("开始新对话", systemImage: "square.and.pencil") {
                    creating = false
                    chat.open(Conversation(coding: false))
                    typing = true
                }
                Button("模型设置", systemImage: "slider.horizontal.3") { showSettings() }
            } label: {
                Image(systemName: "ellipsis.circle").frame(width: 44, height: 44)
            }.disabled(chat.phase != nil).accessibilityLabel("对话操作")
        }.font(.title3).foregroundStyle(Color.conversationText).padding(.horizontal, 12)
    }

    private func showSettings() {
        typing = false
        if let settings { settings() } else { panel = .models }
    }

    private var input: Binding<String> { creating ? $idea : $chat.draft }

    private var images: Binding<[ChatPhoto]> { creating ? $ideaImages : $chat.draftImages }

    private func submit() {
        if chat.phase != nil { chat.stop(); return }
        typing = false
        guard chat.choice != .unselected else { showSettings(); return }
        if creating { create(.generate(idea)) }
        else { chat.send() }
    }

    private var starters: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text(creating ? "想做什么应用？" : "想聊些什么？")
                    .font(.title.bold()).padding(.top, 26).padding(.bottom, 8)
                ForEach(creating ? ["做一个每天记录喝水的小工具", "做一个可以撤销的计数器", "制作一个按日期整理的待办清单"] :
                            ["用三句话介绍你自己", "给我三个周末拍照的创意", "解释一下什么是量化"], id: \.self) { prompt in
                    Button { input.wrappedValue = prompt; typing = true } label: {
                        HStack(spacing: 12) {
                            Text(prompt).font(.subheadline).multilineTextAlignment(.leading)
                            Spacer(minLength: 0)
                            Image(systemName: "arrow.up.left").font(.caption).foregroundStyle(.secondary)
                        }.padding(16).frame(maxWidth: .infinity, minHeight: 50)
                            .background(Color.conversationSurface, in: RoundedRectangle(cornerRadius: 16))
                    }.buttonStyle(.plain)
                }
                if creating {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 24) { offlineChoices }
                        VStack(alignment: .leading, spacing: 6) { offlineChoices }
                    }.font(.subheadline.weight(.medium))
                }
            }.padding(.horizontal, 20).padding(.bottom, 20)
        }.modifier(ConversationKeyboardDismissal(focus: $typing))
    }

    @ViewBuilder private var offlineChoices: some View {
        Button("试试计数器", systemImage: "number.square") { typing = false; create(.sample) }
            .frame(minHeight: 44).accessibilityIdentifier("create.sample")
        Button("试试 3D 游戏", systemImage: "cube") { typing = false; create(.game) }
            .frame(minHeight: 44).accessibilityIdentifier("create.game")
        Button("手写代码", systemImage: "chevron.left.forwardslash.chevron.right") { typing = false; create(.code) }
            .frame(minHeight: 44).accessibilityIdentifier("create.code")
    }

    private var thread: some View {
        ConversationScrollView {
            LazyVStack(alignment: .leading, spacing: 28) {
                ForEach(chat.conversation.messages) { message in
                    MessageBlock(message: message,
                                 progress: chat.conversation.messages.last?.id == message.id ? chat.phase : nil)
                }
            }.padding(.horizontal, 20).padding(.vertical, 22)
        }
        .modifier(ConversationKeyboardDismissal(focus: $typing))
    }

    private var composer: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !images.wrappedValue.isEmpty {
                DraftPhotoStrip(images: images, text: input, loading: $preparingPhotos)
            }
            if preparingPhotos { ProgressView("正在处理图片…").font(.caption).padding(.horizontal, 8) }
            TextField(creating ? "描述你想创作的应用" : chat.draftImages.isEmpty ? "发消息给Nuvex" : "想了解图片中的什么？", text: input, axis: .vertical)
                .focused($typing).lineLimit(1...5).padding(.horizontal, 8).padding(.top, 8)
                .frame(minHeight: 46, alignment: .topLeading).tint(.conversationSend)
                .accessibilityIdentifier(creating ? "create.idea" : "chat.input")
            HStack(alignment: .bottom, spacing: 6) {
                ChatPhotoPicker(images: images, loading: $preparingPhotos) { typing = false }
                ModelDestinationRow(settings: showSettings)
                    .frame(maxWidth: .infinity, alignment: .leading)
                if typing {
                    Button { typing = false } label: {
                        Image(systemName: "keyboard.chevron.compact.down").frame(width: 36, height: 44)
                    }.accessibilityLabel("收起键盘")
                        .transition(.opacity)
                }
                Button(action: submit) {
                    Image(systemName: chat.phase != nil ? "stop.fill" : creating ? "sparkles" : "arrow.up")
                        .font(.subheadline.weight(.semibold)).foregroundStyle(.white)
                        .frame(width: 34, height: 34).background(Color.conversationSend, in: Circle())
                        .frame(width: 44, height: 44).contentShape(Rectangle())
                }
                .accessibilityLabel(chat.phase != nil ? "停止生成" : creating ? "创建应用" : "发送")
                .accessibilityIdentifier(creating ? "create.submit" : "chat.send")
                .opacity(cannotSend ? 0.45 : 1).disabled(cannotSend)
            }
            .animation(reduceMotion ? nil : .easeInOut(duration: 0.2), value: typing)
        }.padding(12).modifier(StudioFloatingSurface())
            .padding(.horizontal, 14).padding(.bottom, 8)
    }
    private var cannotSend: Bool {
        if chat.phase != nil { return false }
        if chat.busy || preparingPhotos { return true }
        if !images.wrappedValue.isEmpty {
            if !chat.acceptsImages && chat.choice != .unselected { return true }
            if !creating { return false }
        }
        return input.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
}
