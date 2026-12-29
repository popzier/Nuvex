import SwiftUI

@MainActor final class AppSession: ObservableObject {
    @Published var node: NativeNode?
    private(set) var bar: NativeNode?
    private(set) var depth = 1
    private(set) var page = "home"
    @Published var error: String?
    @Published var notice: String?
    @Published var permission: AppPermission?
    @Published private(set) var waiting = false
    private var requestCount = 0
    private var task: Task<Void, Never>?
    private weak var chat: LocalChat?
    private var script: NativeScript?
    private(set) var project: CodingWorkspace?
    private var clockTask: Task<Void,Never>?
    private var foreground = true
    private var nextWake: Double?
    private var lastStorage: (String,String)?

    func setForeground(_ active: Bool) {
        foreground = active
        scheduleClock()
    }

    private func scheduleClock() {
        clockTask?.cancel()
        clockTask = nil
        guard foreground, !waiting, error == nil, let nextWake, nextWake.isFinite else { return }
        let delay = min(86400, max(0.01, nextWake / 1000 - Date().timeIntervalSince1970))
        clockTask = Task { [weak self] in
            do { try await Task.sleep(for: .seconds(delay)) } catch { return }
            guard let self, !Task.isCancelled, self.foreground else { return }
            self.send(-4)
        }
    }

    func load(_ workspace: CodingWorkspace, chat: LocalChat? = nil) {
        close()
        self.chat = chat
        do {
            project = workspace
            let source = try workspace.execute("read_file", args: ["path":"main.js"])
            script = try NativeScript(source: source, project: workspace)
            send(-1)
        } catch { self.error = error.localizedDescription }
    }

    func close() {
        clockTask?.cancel()
        clockTask = nil
        nextWake = nil
        lastStorage = nil
        project = nil
        task?.cancel()
        task = nil
        script = nil
        error = nil
        notice = nil
        depth = 1
        page = "home"
        bar = nil
        permission = nil
        node = nil
        waiting = false
    }

    func send(_ action: Int, _ value: Any = "") {
        guard !waiting, permission == nil else { return }
        requestCount = 0
        step(action, value)
    }

    private func step(_ action: Int, _ value: Any) {
        guard let script, let project, error == nil else { return }
        clockTask?.cancel()
        script.run(action, input: value) { [weak self] result in
            guard let self, self.script === script, self.error == nil,
                  !self.waiting || action == -2 else { return }
            do {
                let frame = try result.get()
                if action != -1, self.lastStorage?.0 != frame.state || self.lastStorage?.1 != frame.collections {
                    try project.saveRuntime(state:frame.state, collections:frame.collections)
                    self.lastStorage = (frame.state,frame.collections)
                }
                self.nextWake = frame.wake
                self.bar = frame.bar
                self.depth = frame.depth
                self.page = frame.page
                self.node = frame.root
                self.notice = frame.failure
                self.waiting = frame.request != nil
                self.scheduleClock()
                if let request = frame.request {
                    self.requestCount += 1
                    guard self.requestCount <= 8 else { throw LocalFailure("单次操作请求过多") }
                    do {
                        guard let chat = self.chat else { throw LocalFailure("服务不可用") }
                        let permission = try AppPermission(request, chat: chat)
                        let saved = try AppServiceSettings.load(project)
                        let decision = saved.rules.first(where:{$0.id == permission.scope})?.decision ?? .ask
                        self.permission = permission
                        if decision == .deny { self.respond(false) }
                        else if decision == .allow && permission.canRemember { self.respond(true) }
                    } catch { self.step(-2, ["error":error.localizedDescription]) }
                }
            } catch { self.error = error.localizedDescription }
        }
    }

    func respond(_ allowed: Bool, image: UIImage? = nil, remember: Bool = false) {
        guard let permission, let chat, let script, let project else { return }
        if remember || (try? AppServiceSettings.load(project).rules.contains(where:{$0.id == permission.scope})) == false {
            do {
                var saved = try AppServiceSettings.load(project)
                saved.set(remember ? (allowed ? .allow : .deny) : .ask,for:permission)
                try saved.save(project,notify:false)
            } catch { self.permission = nil; step(-2,["error":error.localizedDescription]); return }
        }
        self.permission = nil
        guard allowed else { step(-2, ["error":"用户拒绝了请求"]); return }
        task = Task { [weak self] in
            let result: [String:String]
            do {
                try Task.checkCancellation()
                let value: String
                switch permission.request.kind {
                case .ai: value = try await chat.appReply(permission.content, model: permission.model)
                case .http, .post: value = try await permission.request.fetch(project:project)
                case .notify: value = try await LocalReminder.parse(permission.request.text).schedule(in:project)
                case .cancelNotification: value = LocalReminder.cancel(permission.request.text,in:project)
                case .location: value = try await OneShotPosition().current()
                case .nearby: value = try await PlacePoint.parse(permission.request.system).nearby(permission.request.text)
                case .photo:
                    guard let image else { throw LocalFailure("照片获取已取消或设备不可用") }
                    value = try await ProjectPhoto.save(image,in:project)
                }
                result = ["value":value]
            } catch { result = ["error":error.localizedDescription] }
            guard !Task.isCancelled, let self, self.script === script else { return }
            self.task = nil
            self.step(-2, result)
        }
    }

    func cancel() {
        guard task != nil || permission != nil else { return }
        permission = nil
        task?.cancel()
        task = nil
        step(-2, ["error":"请求已取消"])
    }
}

struct NativeCanvas: View {
    @EnvironmentObject private var chat: LocalChat
    @Environment(\.scenePhase) private var phase
    let project: CodingWorkspace
    let revision: UUID
    @ObservedObject var session: AppSession
    var body: some View {
        Group {
            if let error = session.error {
                ContentUnavailableView("运行失败", systemImage: "exclamationmark.triangle", description: Text(error))
            } else if let node = session.node {
                ScrollView {
                    NativeElement(n: node, session: session).frame(maxWidth: .infinity).padding(20)
                }.id(session.depth).scrollDismissesKeyboard(.interactively)
                    .safeAreaInset(edge: .bottom, spacing: 0) {
                        if let bar = session.bar {
                            NativeActionBar(buttons: bar.children, session: session)
                        }
                    }
            } else { ProgressView() }
        }
        .disabled(session.waiting)
        .safeAreaInset(edge: .bottom) {
            if session.waiting && session.permission == nil && session.error == nil {
                HStack {
                    ProgressView()
                    Text("正在请求")
                    Spacer()
                    Button("取消") { session.cancel() }.frame(minHeight: 44)
                }.padding(.horizontal)
            } else if let notice = session.notice {
                Text(notice).foregroundStyle(.red).font(.footnote).padding()
            }
        }
        .sheet(item: $session.permission) { permission in
            AppPermissionView(permission: permission) { allowed, image, remember in
                guard session.permission?.id == permission.id else { return }
                session.respond(allowed,image:image,remember:remember)
            }
        }
        .onReceive(NotificationCenter.default.publisher(for:.init("AppServiceSettingsChanged"))) { event in
            if event.object as? String == project.root.lastPathComponent { session.cancel() }
        }
        .onChange(of: phase, initial: true) { _, next in
            session.setForeground(next == .active)
            if next == .background { session.cancel() }
        }
        .onChange(of: revision, initial: true) { _, _ in
            session.close()
            session.load(project, chat: chat)
        }
        .onDisappear {
            // A full-screen camera may temporarily cover the canvas.
            if session.permission?.request.kind != .photo { session.close() }
        }
    }
}

private struct NativeActionBar: View {
    let buttons: [NativeNode]
    let session: AppSession
    @Environment(\.accessibilityReduceTransparency) private var opaque
    @Environment(\.dynamicTypeSize) private var size

    private var controls: some View {
        let layout = size.isAccessibilitySize
            ? AnyLayout(VStackLayout(spacing: 4))
            : AnyLayout(HStackLayout(spacing: 8))
        return layout {
            ForEach(buttons.indices, id: \.self) { index in
                let item = buttons[index]
                let secondary = item.style == "secondary"
                Button {
                    if let id = item.action { session.send(id) }
                } label: {
                    Group {
                        if let symbol = item.symbol { Label(item.text, systemImage: symbol) }
                        else { Text(item.text) }
                    }.font(.body.weight(.semibold))
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 14).padding(.vertical, 6)
                        .frame(maxWidth: .infinity, minHeight: 44)
                        .foregroundStyle(secondary ? Color.primary : .nuvexContrast)
                        .background(secondary ? Color.clear : Color.nuvex, in: Capsule())
                        .contentShape(Rectangle())
                }.buttonStyle(.plain).disabled(item.disabled == true)
            }
        }.padding(6)
    }

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 28, style: .continuous)
        Group {
            if buttons.count == 1, let item = buttons.first, item.style != "secondary",
               !opaque, #available(iOS 26.0, *) {
                Button {
                    if let id = item.action { session.send(id) }
                } label: {
                    Group {
                        if let symbol = item.symbol { Label(item.text, systemImage: symbol) }
                        else { Text(item.text) }
                    }.font(.headline).frame(maxWidth: .infinity, minHeight: 44)
                }.buttonStyle(.glassProminent).tint(.nuvex).disabled(item.disabled == true)
            } else if opaque {
                controls.background(Color(uiColor: .secondarySystemBackground), in: shape)
            } else if #available(iOS 26.0, *) {
                controls.glassEffect(.regular, in: shape)
            } else {
                controls.background(.regularMaterial, in: shape)
                    .shadow(color: .black.opacity(0.1), radius: 8, y: 3)
            }
        }.frame(maxWidth: 520).padding(.horizontal, 16).padding(.vertical, 8)
    }
}

private struct SummaryTile: View {
    let node: NativeNode
    @Environment(\.dynamicTypeSize) private var size
    @Environment(\.colorScheme) private var scheme

    private var tint: Color {
        switch node.color {
        case "orange": return .orange
        case "green": return .green
        case "blue": return .blue
        case "teal": return .teal
        case "red": return .red
        case "purple": return .purple
        case "indigo": return .indigo
        case "secondary": return .secondary
        default: return .nuvex
        }
    }

    private var base: Color { Color(uiColor: .secondarySystemGroupedBackground) }

    private var heroForeground: Color {
        if node.style == "landscape" { return .white }
        switch node.color {
        case "orange", "green", "blue", "teal", "red", "purple", "indigo", "secondary": return .white
        default: return .nuvexContrast
        }
    }

    @ViewBuilder private func symbol(_ points: CGFloat) -> some View {
        if let name = node.symbol, !name.isEmpty {
            Image(systemName: name).symbolRenderingMode(.multicolor)
                .font(.system(size: points, weight: .medium))
                .accessibilityHidden(true)
        }
    }

    private var hero: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(node.text).font(.title2.bold())
                Spacer(minLength: 4)
                if node.action != nil { Image(systemName: "chevron.right").font(.subheadline.bold()) }
            }
            HStack(spacing: 8) {
                Text(node.value).font(.system(size: 64, weight: .medium, design: .rounded))
                    .monospacedDigit().lineLimit(1).minimumScaleFactor(0.45)
                    .layoutPriority(1).frame(minHeight: 76)
                Spacer(minLength: 0)
                symbol(size.isAccessibilitySize ? 36 : 62).fixedSize()
            }
            if let subtitle = node.subtitle { Text(subtitle).font(.headline) }
            if let caption = node.caption { Text(caption).font(.subheadline).foregroundStyle(heroForeground.opacity(0.92)) }
        }
        .foregroundStyle(heroForeground).padding(22)
        .frame(maxWidth: .infinity, minHeight: 204, alignment: .leading)
        .background {
            if node.style == "landscape" {
                Landscape(tone: node.color, dark: scheme == .dark)
            } else {
                LinearGradient(colors: [tint, tint.opacity(0.66)], startPoint: .topLeading, endPoint: .bottomTrailing)
                    .background(.black).overlay(Color.black.opacity(0.22))
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 26, style: .continuous))
    }

    private var row: some View {
        let layout = size.isAccessibilitySize ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8)) : AnyLayout(HStackLayout(spacing: 12))
        return layout {
            if node.symbol != nil {
                symbol(24).foregroundStyle(tint).frame(width: 44, height: 44)
                    .background(tint.opacity(0.12), in: Circle())
            }
            VStack(alignment: .leading, spacing: 4) {
                Text(node.text).font(.headline)
                if let subtitle = node.subtitle { Text(subtitle).font(.subheadline).foregroundStyle(.secondary) }
            }
            if !size.isAccessibilitySize { Spacer(minLength: 0) }
            if !node.value.isEmpty { Text(node.value).font(.system(.title2, design: .rounded).weight(.semibold)).monospacedDigit() }
            if node.action != nil { Image(systemName: "chevron.right").font(.footnote.bold()).foregroundStyle(.tertiary) }
        }.frame(maxWidth: .infinity, minHeight: 52, alignment: .leading)
    }

    private var metric: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 6) {
                symbol(16).foregroundStyle(tint)
                Text(node.text).font(.subheadline.weight(.medium)).foregroundStyle(.secondary)
            }
            Text(node.value).font(.system(.title2, design: .rounded).bold()).monospacedDigit()
                .minimumScaleFactor(0.75)
            if let subtitle = node.subtitle { Text(subtitle).font(.caption).foregroundStyle(.secondary) }
        }.padding(16).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(base, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
    }

    var body: some View {
        Group {
            switch node.type {
            case "Hero": hero
            case "Row": row
            default: metric
            }
        }.contentShape(Rectangle()).accessibilityElement(children: .combine)
    }
}

// A decorative landscape drawn at the card's own size, independent of weather data.
private struct Landscape: View {
    let tone: String?
    let dark: Bool
    private var sky: [Color] {
        if dark || tone == "indigo" { return [.init(red: 0.09, green: 0.13, blue: 0.32), .indigo, .purple] }
        switch tone {
        case "orange": return [.indigo, .pink, .orange]
        case "teal": return [.blue, .teal, .mint]
        case "secondary": return [.init(red: 0.22, green: 0.31, blue: 0.44), .gray, .cyan]
        default: return [.init(red: 0.04, green: 0.28, blue: 0.66), .init(red: 0.15, green: 0.59, blue: 0.95), .cyan]
        }
    }
    var body: some View {
        LinearGradient(colors: sky, startPoint: .topLeading, endPoint: .bottomTrailing)
            .overlay {
                Canvas { context, size in
                    let w = size.width, h = size.height
                    let ridges: [[CGFloat]] = [
                        [0.64,0.72,0.66,0.77,0.71,0.63,0.69,0.58,0.67,0.59,0.63],
                        [0.67,0.76,0.81,0.72,0.78,0.83,0.79,0.71,0.76,0.69,0.74],
                        [0.82,0.86,0.80,0.88,0.94,0.88,0.91,0.85,0.82,0.77,0.79]
                    ]
                    for (i, ridge) in ridges.enumerated() {
                        var path = Path()
                        path.move(to: CGPoint(x: 0, y: h))
                        for (j, y) in ridge.enumerated() {
                            path.addLine(to: CGPoint(x: CGFloat(j) * w / 10, y: y * h))
                        }
                        path.addLine(to: CGPoint(x: w, y: h))
                        path.closeSubpath()
                        context.fill(path, with: .color(i == 0 ? .white.opacity(0.17) : .indigo.opacity(0.22)))
                    }
                }
            }
            .overlay(LinearGradient(colors: [.black.opacity(0.23), .clear], startPoint: .leading, endPoint: .trailing))
            .overlay(LinearGradient(colors: [.clear, .black.opacity(0.34)], startPoint: .center, endPoint: .bottom))
    }
}

import Charts

private struct NativeChart: View {
    let node: NativeNode
    var body: some View {
        let points = node.points ?? []
        VStack(alignment: .leading, spacing: 12) {
            if !node.text.isEmpty { Text(node.text).font(.headline) }
            if points.isEmpty {
                Text("暂无数据").foregroundStyle(.secondary).frame(maxWidth: .infinity, minHeight: 100)
            } else {
                // Index by position so repeated display labels do not merge marks.
                Chart(points.indices, id: \.self) { i in
                    let point = points[i]
                    let x = PlottableValue.value("序号", String(i))
                    let y = PlottableValue.value("数值", point.value)
                    if node.style == "bar" {
                        BarMark(x: x, y: y).cornerRadius(3).accessibilityLabel(point.label)
                    } else {
                        LineMark(x: x, y: y).accessibilityLabel(point.label)
                        if points.count <= 14 { PointMark(x: x, y: y).accessibilityLabel(point.label) }
                    }
                }
                .chartXAxis {
                    AxisMarks(values: points.indices.map { String($0) }) { tick in
                        if let key = tick.as(String.self), let i = Int(key), points.indices.contains(i),
                           i % max(1, (points.count + 6) / 7) == 0 {
                            AxisValueLabel { Text(points[i].label) }
                        }
                    }
                }
                .foregroundStyle(Color.nuvex).frame(height: 180)
            }
        }
    }
}

private struct NativeElement: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    let n: NativeNode
    let session: AppSession
    private var children: some View {
        ForEach(n.children.indices, id: \.self) { i in
            NativeElement(n: n.children[i], session: session)
        }
    }
    private var font: Font {
        if let size = n.fontSize { return .system(size: max(8,size), design: .rounded) }
        switch n.font {
        case "title": return .title.bold()
        case "headline": return .headline
        case "caption": return .caption
        case "largeTitle": return .largeTitle
        default: return .body
        }
    }
    private func send(_ input: Any = "") { if let id = n.action { session.send(id,input) } }
    @ViewBuilder private var component: some View {
        switch n.type {
        case "Hero", "Row", "Metric":
            if n.action != nil {
                Button { send() } label: { SummaryTile(node: n) }
                    .buttonStyle(.plain).accessibilityLabel(n.text)
                    .accessibilityValue([n.value, n.subtitle, n.caption].compactMap { $0 }.joined(separator: "，"))
            } else { SummaryTile(node: n) }
        case "Grid":
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: n.spacing ?? 12),
                                     count: typeSize.isAccessibilitySize ? 1 : 2), spacing: n.spacing ?? 12) { children }
        case "HStack": HStack(spacing: n.spacing ?? 10) { children }
        case "ZStack": ZStack { children }
        case "Card":
            VStack(alignment: .leading, spacing: n.spacing ?? 12) { children }
                .frame(maxWidth:.infinity,alignment:.leading).padding()
                .background(Color(uiColor:.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius:18))
        case "List","ScrollView": LazyVStack(spacing:n.spacing ?? 12) { children }
        case "VStack":
            VStack(alignment: n.align == "leading" ? .leading : .center, spacing:n.spacing ?? 16) { children }
                .frame(maxWidth: n.align == "leading" ? .infinity : nil, alignment: .leading)
        case "Spacer": Spacer()
        case "Divider": Divider()
        case "Icon": Image(systemName:n.text).font(n.fontSize == nil ? .largeTitle : font).foregroundStyle(Color.nuvex)
        case "Button":
            if n.style == "secondary" { Button(n.text) { send() }.buttonStyle(.bordered) }
            else { Button(n.text) { send() }.buttonStyle(.borderedProminent).controlSize(.large) }
        case "TextField":
            TextField(n.text, text: Binding(get:{ n.value },set:{ send($0) })).textFieldStyle(.roundedBorder)
        case "PhotoImage":
            ProjectPhotoView(url: session.project.flatMap { ProjectPhoto.file(n.text,in:$0) })
        case "Chart": NativeChart(node: n)
        case "TextEditor":
            TextField(n.text, text: Binding(get: { n.value }, set: { send($0) }), axis: .vertical)
                .lineLimit(3...10).textFieldStyle(.roundedBorder)
        case "Picker":
            let selection = Binding(get: { n.value }, set: { send($0) })
            let options = n.options ?? []
            let picker = Picker(n.text, selection: selection) {
                ForEach(options, id: \.self) { Text($0).tag($0) }
            }
            if n.style == "segmented", options.count <= 4, !typeSize.isAccessibilitySize {
                picker.pickerStyle(.segmented)
            } else {
                LabeledContent(n.text) { picker.labelsHidden().pickerStyle(.menu) }
            }
        case "DatePicker":
            let parts: DatePickerComponents = n.style == "time" ? .hourAndMinute :
                n.style == "datetime" ? [.date, .hourAndMinute] : .date
            DatePicker(n.text, selection: Binding(get: {
                Date(timeIntervalSince1970: (Double(n.value) ?? 0) / 1000)
            }, set: { send(($0.timeIntervalSince1970 * 1000).rounded()) }), displayedComponents: parts)
        case "Stepper":
            if let lo = n.minimum, let hi = n.maximum, let step = n.increment, lo < hi, step > 0 {
                Stepper(value: Binding(get: { Double(n.value) ?? lo }, set: { send($0) }),
                        in: lo...hi, step: step) {
                    Text("\(n.text) · \(n.value)").monospacedDigit()
                }
            }
        case "Toggle": Toggle(n.text,isOn: Binding(get:{ n.value == "true" },set:{ send($0) }))
        case "Slider": Slider(value:Binding(get:{ fraction },set:{ send($0) }))
        case "ProgressView": ProgressView(value:fraction)
        default: Text(n.text).font(font).bold(n.bold == true).foregroundStyle(
            ["red":Color.red,"green":.green,"orange":.orange,"blue":.blue,"purple":.purple,"secondary":.secondary][n.color ?? ""] ?? .primary)
        }
    }
    private var fraction: Double { min(1,max(0,Double(n.value) ?? 0)) }
    var body: some View { component.padding(n.padding ?? 0).disabled(n.disabled == true) }
}

#if DEBUG
extension LocalChat {
    func nativeSmoke(_ mode: String) async {
        if mode == "intent" { await nativeIntentSmoke(); return }
        let report = URL.cachesDirectory.appendingPathComponent("NativeSmoke.json")
        var results = [String:String]()
        func log(_ key:String,_ value:String) {
            results[key] = value
            try? JSONEncoder().encode(results).write(to: report,options:.atomic)
        }
        do {
            log("provider",activeLabel)
            log("source",choice.isLocal ? "local" : "remote")
            if let id = UUID(uuidString: mode) {
                let p = try CodingWorkspace(id:id)
                let code = try p.execute("read_file", args:["path":"main.js"])
                let frame = try await NativeScript.validate(code,project:p)
                log("restored",frame.state)
                return
            }
            let id = UUID()
            let p = try CodingWorkspace(id:id)
            try MiniApp(id:id,name:"随手计数",icon:"").save(in:p)
            open(Conversation(id:id, coding:true))
            log("id",id.uuidString)
            draft = "做一个计数器，标题随手计数，初始值为0，点击增加按钮每次加2，还能重置。用 count 作存储键。"
            send()
            while phase != nil { try await Task.sleep(for:.milliseconds(100)) }
            log("answer",conversation.messages.last?.note ?? "未发送")
            let code = try p.execute("read_file",args:["path":"main.js"])
            log("code",code)
            guard let icon = try p.app().suggestedIcon else { throw LocalFailure("缺少自动图标") }
            log("icon", icon.symbol + " " + icon.palette)
            let session = AppSession()
            session.load(p)
            func waitFor(_ predicate: () -> Bool) async throws {
                for _ in 0..<100 {
                    if let error = session.error { throw LocalFailure(error) }
                    if predicate() { return }
                    try await Task.sleep(for:.milliseconds(40))
                }
                throw LocalFailure("等待运行超时")
            }
            try await waitFor { session.node != nil }
            func find(_ node:NativeNode) -> Int? {
                if node.type == "Button" { return node.action }
                return node.children.compactMap(find).first
            }
            log("actionBar",session.bar?.children.map(\.text).joined(separator:",") ?? "")
            guard let action = find(session.bar ?? session.node!) else { throw LocalFailure("找不到按钮") }
            session.send(action)
            try await waitFor { (try? p.storedValues()["state"]) != nil }
            log("tap",try p.storedValues()["state"] ?? "")
            let edited = code.replacingOccurrences(of:"随手计数",with:"新的计数器") + "\n// manual edit"
            _ = try await NativeScript.validate(edited,project:p)
            try p.saveSource(edited,name:"main.js")
            let oldVersions = try p.snapshots(for:"main.js")
            guard let old = oldVersions.first else { throw LocalFailure("没有历史版本") }
            draft = "只把增加按钮文字改为再加一次，保留现有标题和每次加2的行为。"
            send()
            while phase != nil { try await Task.sleep(for:.milliseconds(100)) }
            let modified = try p.execute("read_file",args:["path":"main.js"])
            log("modified",modified)
            let storedIcon = try p.app().suggestedIcon
            guard storedIcon?.symbol == icon.symbol, storedIcon?.palette == icon.palette else {
                throw LocalFailure("编辑后图标发生变化")
            }
            let after = try await NativeScript.validate(modified,project:p)
            log("afterEdit",after.state)
            let copy = try duplicate(p.app())
            let copyProject = try CodingWorkspace(id:copy.id)
            guard try copyProject.storedValues().isEmpty,
                  try copyProject.execute("read_file",args:["path":"main.js"]) == modified else { throw LocalFailure("复制失败") }
            try deleteApp(copy)
            log("copy","isolated")
            try p.saveSource(String(contentsOf:old,encoding:.utf8),name:"main.js")
            guard try p.execute("read_file",args:["path":"main.js"]) == code else { throw LocalFailure("回退失败") }
            log("rollback",try await NativeScript.validate(code,project:p).state)
        } catch { log("error",error.localizedDescription) }
    }
}
#endif

#if DEBUG
extension LocalChat {
    func nativeIntentSmoke() async {
        let key = ProcessInfo.processInfo.environment["QWEN_NATIVE_INTENT"] ?? "converter"
        let cases: [String:(String,String)] = [
            "converter": ("温度换算", "创建摄氏转华氏温度换算小程序。提供一个摄氏温度输入框，输入后实时显示华氏温度，公式 F=C*9/5+32，支持小数。页面标题为温度换算。"),
            "converter_alt": ("温度工具", "做一个温度工具：用户填写摄氏数值，华氏结果要随输入即时变化，不需要点按钮。换算关系为 F=C×1.8+32，支持负数和小数。"),
            "note": ("留言板", "创建留言板小程序。输入框是留言草稿，只有点击保存按钮才更新下方已保存内容。未保存的草稿修改不得覆盖已保存留言，重新打开仍显示上次保存的内容。"),
            "split": ("账单分摊", "创建账单分摊小程序，提供账单金额和人数两个输入框，输入后实时显示每人应付金额。金额除以人数，支持小数。人数为0时显示请输入有效人数，不得显示Infinity或NaN。"),
            "textstats": ("字符统计", "创建字符统计小程序。提供一个文本输入框，实时显示总字符数（含空格）和非空格字符数，分别标明总字符数和非空格字符数。空文本两项都显示0。"),
            "settings": ("偏好设置", "创建偏好设置小程序。提供夜间模式和通知两个Toggle开关，默认夜间模式关闭、通知开启。切换后页面文字显示深色或浅色、通知开启或通知关闭，重新打开仍保留设置。")
        ]
        guard let (title, question) = cases[key] else { return }
        let file = URL.cachesDirectory.appendingPathComponent("NativeIntent.json")
        var result: [String:Any] = ["case":key,"question":question,"provider":activeLabel,
                                   "source":choice.isLocal ? "local" : "remote"]
        func save() { try? JSONSerialization.data(withJSONObject:result,options:[.prettyPrinted]).write(to:file,options:.atomic) }
        func nodes(_ node: NativeNode) -> [NativeNode] { [node] + node.children.flatMap(nodes) }
        func texts(_ session: AppSession) -> String {
            session.node.map { nodes($0).filter { $0.type == "Text" }.map(\.text).joined(separator:"\n") } ?? ""
        }
        func wait(_ session: AppSession, _ condition: () -> Bool) async throws {
            for _ in 0..<100 {
                if let error = session.error { throw LocalFailure(error) }
                if condition() { return }
                try await Task.sleep(for:.milliseconds(30))
            }
            throw LocalFailure("需求行为未通过："+texts(session))
        }
        do {
            let id = UUID(); result["id"] = id.uuidString
            let p = try CodingWorkspace(id:id)
            try MiniApp(id:id,name:title,icon:"").save(in:p)
            open(Conversation(id:id,coding:true)); draft = question; save()
            send()
            while phase != nil { try await Task.sleep(for:.milliseconds(100)) }
            result["note"] = conversation.messages.last?.note ?? ""
            let code = try p.execute("read_file",args:["path":"main.js"])
            result["code"] = code
            let session = AppSession(); session.load(p)
            try await wait(session) { session.node != nil }
            result["initialText"] = texts(session)
            func fields() -> [NativeNode] { nodes(session.node!).filter { $0.type == "TextField" || $0.type == "TextEditor" } }
            func input(_ index: Int, _ value: String) async throws {
                guard fields().indices.contains(index), let action = fields()[index].action else {
                    throw LocalFailure("未实现请求的输入框")
                }
                session.send(action,value)
                try await wait(session) { fields().indices.contains(index) && fields()[index].value == value }
            }
            func button(_ label: String) throws -> Int {
                let all = nodes(session.node!) + (session.bar.map(nodes) ?? [])
                guard let action = all.first(where:{$0.type == "Button" && $0.text.contains(label)})?.action else {
                    throw LocalFailure("未实现按钮："+label)
                }
                return action
            }
            func number(_ labels: [String], _ expected: Double) -> Bool {
                let text = texts(session)
                for label in labels {
                    guard let range = text.range(of:label) else { continue }
                    let tail = String(text[range.upperBound...])
                    if let digits = tail.range(of:#"-?\d+(?:\.\d+)?"#, options:.regularExpression),
                       let value = Double(tail[digits]), value == expected { return true }
                }
                return false
            }
            switch key {
            case "converter", "converter_alt":
                for (value, expected) in [("0","32"),("100","212"),("12.5","54.5"),("-40","-40")] {
                    try await input(0,value)
                    try await wait(session) { texts(session).contains(expected) }
                    result["input_"+value] = texts(session)
                }
            case "note":
                try await input(0,"你好Nuvex")
                session.send(try button("保存"))
                try await wait(session) { texts(session).contains("你好Nuvex") }
                try await input(0,"尚未保存的草稿")
                guard texts(session).contains("你好Nuvex") && !texts(session).contains("尚未保存的草稿") else {
                    throw LocalFailure("修改草稿覆盖了已保存留言")
                }
                let reopened = AppSession(); reopened.load(p)
                try await wait(reopened) { texts(reopened).contains("你好Nuvex") }
                result["restoredText"] = texts(reopened)
                session.send(try button("保存"))
                try await wait(session) { texts(session).contains("尚未保存的草稿") && !texts(session).contains("你好Nuvex") }
                let latest = AppSession(); latest.load(p)
                try await wait(latest) { texts(latest).contains("尚未保存的草稿") }
                result["updatedSavedText"] = texts(latest)
            case "split":
                let labels = fields().map(\.text)
                guard let amount = labels.firstIndex(where:{$0.contains("金额") || $0.contains("账单")}),
                      let people = labels.firstIndex(where:{$0.contains("人数")}) else { throw LocalFailure("缺少金额或人数输入框") }
                try await input(amount,"120"); try await input(people,"3")
                try await wait(session) { texts(session).contains("40") }
                result["120_div_3"] = texts(session)
                try await input(amount,"150")
                try await wait(session) { texts(session).contains("50") }
                result["150_div_3"] = texts(session)
                try await input(amount,"100.5")
                try await wait(session) { texts(session).contains("33.5") }
                result["100.5_div_3"] = texts(session)
                try await input(people,"0")
                try await wait(session) {
                    ["有效", "大于0", "正数", "至少", "不能"].contains { texts(session).contains($0) }
                    && !texts(session).contains("Infinity") && !texts(session).contains("NaN")
                }
                result["zero_people"] = texts(session)
            case "textstats":
                for (value,total,plain) in [("A B",3.0,2.0),(" A ",3.0,1.0),("你好世界",4.0,4.0),("",0.0,0.0)] {
                    try await input(0,value)
                    try await wait(session) { number(["总字符数","字符总数"],total) && number(["非空格字符数","非空格数"],plain) }
                    result["text_"+value] = texts(session)
                }
            case "settings":
                func notice(_ target: AppSession, _ enabled: Bool) -> Bool {
                    guard let root = target.node else { return false }
                    let correct = nodes(root).contains { $0.type == "Toggle" && $0.text.contains("通知") && $0.value == String(enabled) }
                    let labels = enabled ? ["开启", "打开"] : ["关闭"]
                    return correct && labels.contains { texts(target).contains($0) }
                }
                func toggle(_ label: String, _ value: Bool) async throws {
                    guard let item = nodes(session.node!).first(where:{$0.type == "Toggle" && $0.text.contains(label)}),
                          let action = item.action else { throw LocalFailure("未实现开关："+label) }
                    session.send(action,value)
                    try await wait(session) { nodes(session.node!).contains { $0.type == "Toggle" && $0.text.contains(label) && $0.value == String(value) } }
                }
                try await wait(session) {
                    texts(session).contains("浅色") && notice(session,true)
                    && nodes(session.node!).contains { $0.type == "Toggle" && $0.text.contains("夜间") && $0.value == "false" }
                }
                try await toggle("夜间",true)
                try await wait(session) { texts(session).contains("深色") }
                let beforeNotice = texts(session)
                try await toggle("通知",false)
                try await wait(session) { notice(session,false) && texts(session) != beforeNotice }
                let reopened = AppSession(); reopened.load(p)
                try await wait(reopened) { texts(reopened).contains("深色") && notice(reopened,false) }
                result["restoredText"] = texts(reopened)
            default: break
            }
            result["passed"] = true
        } catch { result["passed"] = false; result["error"] = error.localizedDescription }
        save()
    }
}
#endif
