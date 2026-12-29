import Foundation
import JavaScriptCore

struct NativeNode: Decodable {
    let type: String
    let text: String
    let value: String
    let action: Int?
    let children: [NativeNode]
    let spacing, fontSize, padding: CGFloat?
    let font, color, style: String?
    let bold, disabled: Bool?
    let options: [String]?
    let minimum, maximum, increment: Double?
    struct Point: Decodable {
        let label: String
        let value: Double
    }
    let points: [Point]?
    let symbol, subtitle, caption, align: String?
}

struct AppRequest: Decodable {
    enum Kind: String, Decodable { case ai, http, post, notify, cancelNotification, photo, location, nearby }
    let kind: Kind
    let text: String
    let system: String
    struct Options: Decodable { let auth: String? }
    var options: Options? = nil
}

struct NativeFrame: Decodable {
    let root: NativeNode
    let bar: NativeNode?
    let state, collections: String
    let wake: Double?
    let page: String
    let depth: Int
    let request: AppRequest?
    let failure: String?
}

// Each instance owns a serial JavaScriptCore context. No filesystem, network,
// Objective-C object or callback into the host is exposed to app scripts.
final class NativeScript: @unchecked Sendable {
    static let sample = """
    const count = State("count", 0)
    function render() {
      return VStack({ spacing: 22, children: [
        Icon("plus.circle.fill"),
        Text("计数器", {font: "title"}),
        Text(count.value, {fontSize: 60, bold: true}),
        ActionBar({children: [
          Button("增加", {onTap: () => count.value++}),
          Button("重置", {style: "secondary", onTap: () => count.value = 0})
        ]})
      ]})
    }
    """
    static let sdk = NativeSDKSource.text
    private let queue = DispatchQueue(label: "studio.script", qos: .userInitiated)
    private var context: JSContext?
    private var dispatch: JSValue?
    private var draw: JSValue?
    private let source: String
    private let initial: [String:String]

    init(source: String, project: CodingWorkspace, stored: [String:String]? = nil) throws {
        self.source = source
        if let stored { initial = stored } else { initial = try project.storedValues() }
    }

    private func step(_ action: Int, _ input: Any) throws -> NativeFrame {
        if context == nil {
            let js = JSContext()!
            context = js
            let code = """
            (function(data,stored) {
            "use strict";
            const collections=Object.assign(Object.create(null),stored);
            \(Self.sdk)
            const renderApp = (() => { // Allow app-local helper names without shadowing host state.
            \(source)
            return () => render();
            })();
            return {dispatch:__bridge.dispatch, draw: function() {
              const status = __bridge.snapshot();
              actions=[]; size=0;
              const root=visit(renderApp());
              let bar;
              if (root.children.some(c=>c.type==='ActionBar')) {
                bar=root.children.pop();
                if (root.type!=='VStack' || bar.type!=='ActionBar' || root.children.some(c=>c.type==='ActionBar')
                    || bar.children.length<1 || bar.children.length>2 || bar.children.some(c=>c.type!=='Button'))
                  throw Error("根 VStack 末尾仅可放一个 ActionBar，内含一到两个 Button");
              }
              return JSON.stringify({root,bar,state:JSON.stringify(data),collections:JSON.stringify(collections),...status});
            }};
            })
            """
            let factory = js.evaluateScript(code)
            try check(js)
            let values = try ["state","collections"].map { key in
                try JSONSerialization.jsonObject(with: Data((initial[key] ?? "{}").utf8))
            }
            let runtime = factory?.call(withArguments: values)
            try check(js)
            dispatch = runtime?.objectForKeyedSubscript("dispatch")
            draw = runtime?.objectForKeyedSubscript("draw")
        }
        // Use separate JS entry points so JavaScriptCore drains microtasks before render().
        if action != -1 {
            dispatch?.call(withArguments: [action, input])
            try check(context!)
        }
        let output = draw?.call(withArguments: [])
        try check(context!)
        guard let output, output.isString, let text = output.toString(), text.utf8.count <= 2_000_000 else {
            throw LocalFailure("无法渲染，请检查 render() 返回值或减少数据量")
        }
        let frame = try JSONDecoder().decode(NativeFrame.self, from: Data(text.utf8))
        guard action != -1 || frame.request == nil else { throw LocalFailure("仅允许从事件发起请求") }
        return frame
    }

    private func check(_ js: JSContext) throws {
        if let error = js.exception { throw LocalFailure(error.toString() ?? "脚本错误") }
    }

    // Timeout detaches the UI from a stuck VM. Late frames cannot write data.
    @MainActor
    func run(_ action: Int = -1, input: Any = "", completion: @escaping (Result<NativeFrame,Error>) -> Void) {
        var pending = true
        let finish: @MainActor (Result<NativeFrame,Error>) -> Void = { result in
            if pending { pending = false; completion(result) }
        }
        DispatchQueue.main.asyncAfter(deadline: .now()+2) { finish(.failure(LocalFailure("脚本执行超时，请检查循环"))) }
        queue.async {
            let result = Result { try self.step(action, input) }
            DispatchQueue.main.async { finish(result) }
        }
    }

    @MainActor static func validate(_ source: String, project: CodingWorkspace) async throws -> NativeFrame {
        let script = try NativeScript(source: source, project: project)
        return try await withCheckedThrowingContinuation { continuation in
            script.run { continuation.resume(with: $0) }
        }
    }

    struct InteractionReport {
        let events, requests: Int
        var summary: String { "交互检查通过 · \(events) 个操作 · \(requests) 个请求拒绝场景" }
    }

    @MainActor static func validateInteractions(_ source: String, project: CodingWorkspace) async throws -> InteractionReport {
        func nodes(_ frame: NativeFrame) -> [NativeNode] {
            func flatten(_ n:NativeNode) -> [NativeNode] { n.disabled == true ? [] : [n] + n.children.flatMap(flatten) }
            return flatten(frame.root) + (frame.bar.map(flatten) ?? [])
        }
        var events = 0, requests = 0
        // Recreate each branch so one destructive event cannot hide other controls.
        let reference = try await validate(source,project:project)
        let controls = nodes(reference).filter { $0.action != nil && $0.disabled != true }
        for index in controls.indices.prefix(16) {
            let vm = try NativeScript(source:source,project:project)
            func step(_ action:Int = -1,_ value:Any = "") async throws -> NativeFrame {
                try await withCheckedThrowingContinuation { continuation in
                    vm.run(action,input:value) { continuation.resume(with:$0) }
                }
            }
            func checked(_ action:Int,_ value:Any,_ label:String) async throws -> NativeFrame {
                events += 1
                var frame: NativeFrame
                do { frame = try await step(action,value) }
                catch { throw LocalFailure("交互检查失败 [" + label + "]：" + error.localizedDescription) }
                for _ in 0..<8 where frame.request != nil {
                    requests += 1
                    frame = try await step(-2,["error":"用户拒绝了请求"])
                }
                if let failure = frame.failure { throw LocalFailure("交互检查失败 [" + label + "]：" + failure) }
                guard frame.request == nil else { throw LocalFailure("交互检查失败：拒绝后仍不断请求服务") }
                return frame
            }
            var frame = try await step()
            let label = controls[index].text
            for depth in 0..<3 {
                let current = nodes(frame).filter { $0.action != nil && $0.disabled != true }
                let position = depth == 0 ? index : 0
                guard current.indices.contains(position), let action = current[position].action else { break }
                let control = current[position]
                let value: Any
                switch control.type {
                case "TextField","TextEditor": value = "3"
                case "Toggle": value = control.value != "true"
                case "Slider": value = 0.75
                case "Stepper": value = min(control.maximum ?? 100,(Double(control.value) ?? 0) + (control.increment ?? 1))
                case "Picker": value = control.options?.first(where:{$0 != control.value}) ?? control.value
                case "DatePicker": value = (Double(control.value) ?? 0) + 86400000
                default: value = ""
                }
                let oldPage = frame.page
                frame = try await checked(action,value,label)
                if frame.page == oldPage { break }
            }
            if frame.depth > 1 { _ = try await checked(-3,"","返回上一页") }
            let restored = try NativeScript(source:source,project:project,stored:["state":frame.state,"collections":frame.collections])
            let reopened: NativeFrame = try await withCheckedThrowingContinuation { continuation in
                restored.run { continuation.resume(with:$0) }
            }
            for (old,new) in [(frame.state,reopened.state),(frame.collections,reopened.collections)] {
                let before = try JSONSerialization.jsonObject(with:Data(old.utf8)) as? NSDictionary
                let after = try JSONSerialization.jsonObject(with:Data(new.utf8)) as? NSDictionary
                guard before?.isEqual(after) == true else { throw LocalFailure("交互检查失败 [" + label + "]：重启脚本覆盖了已保存数据") }
            }
        }
        return InteractionReport(events:events,requests:requests)
    }

    static func requiresLiveInput(_ request: String) -> Bool {
        let live = ["实时", "即时", "立即", "real-time", "live update"].contains { request.localizedCaseInsensitiveContains($0) }
        let input = ["输入", "填写", "input"].contains { request.localizedCaseInsensitiveContains($0) }
        return live && input && !requiresManualSave(request)
    }

    static func requiresManualSave(_ request: String) -> Bool {
        var interaction = request
        for phrase in ["不需要点击保存", "无需点击保存", "不用点击保存", "不必点击保存"] {
            interaction = interaction.replacingOccurrences(of:phrase,with:"")
        }
        return ["点击保存", "保存按钮", "按下保存", "click save", "save button"].contains {
            interaction.localizedCaseInsensitiveContains($0)
        }
    }

    /// Probe generated input events in an isolated VM. These frames are never
    /// committed to project storage; validation cannot overwrite user data.
    @MainActor static func validateGenerated(_ source: String, project: CodingWorkspace, request: String) async throws -> NativeFrame {
        let script = try NativeScript(source: source, project: project)
        func frame(_ action: Int = -1, _ input: Any = "") async throws -> NativeFrame {
            try await withCheckedThrowingContinuation { continuation in
                script.run(action, input: input) { continuation.resume(with: $0) }
            }
        }
        func nodes(_ node: NativeNode) -> [NativeNode] { [node] + node.children.flatMap(nodes) }
        func fields(_ value: NativeFrame) -> [NativeNode] { nodes(value.root).filter { $0.type == "TextField" || $0.type == "TextEditor" } }
        func outputs(_ value: NativeFrame) -> [String] {
            nodes(value.root).filter { ["Text", "Icon", "ProgressView", "Hero", "Row", "Metric", "Chart"].contains($0.type) }
                .map { node in
                    [node.type, node.text, node.value, node.color, node.subtitle, node.caption, node.symbol, node.points?.map { String($0.value) }.joined(separator: ",")]
                        .compactMap { $0 }.joined(separator: "|")
                }
        }
        let initial = try await frame()
        if request.contains("草稿") && requiresManualSave(request), fields(initial).count == 1 {
            var current = initial
            if let input = fields(current).first?.action {
                current = try await frame(input, "验证留言A")
                let controls = nodes(current.root) + (current.bar.map(nodes) ?? [])
                guard let save = controls.first(where: { $0.type == "Button" && $0.text.contains("保存") })?.action else {
                    throw LocalFailure("需求要求保存草稿，但没有保存按钮。")
                }
                current = try await frame(save)
                guard outputs(current).contains(where: { $0.contains("验证留言A") }) else {
                    throw LocalFailure("点击保存后，没有显示已保存的留言。请用独立 State 保存已提交内容。")
                }
                guard let next = fields(current).first?.action else { throw LocalFailure("保存后没有保留草稿输入框。") }
                current = try await frame(next, "尚未保存B")
                guard outputs(current).contains(where: { $0.contains("验证留言A") }) else {
                    throw LocalFailure("修改草稿覆盖了已保存内容。必须用两个独立 State 保存草稿和已提交内容，保存按钮只负责把草稿复制到已保存 State。")
                }
            }
        }
        guard requiresLiveInput(request) else { return initial }
        let count = min(8, fields(initial).count)
        guard count > 0 else { throw LocalFailure("需求要求实时输入，但界面没有 TextField 或 TextEditor。请实现请求的输入控件。") }
        var current = initial
        for index in 0..<count {
            guard fields(current).indices.contains(index), let action = fields(current)[index].action else { continue }
            current = try await frame(action, "3")
        }
        for index in 0..<count {
            guard fields(current).indices.contains(index), let action = fields(current)[index].action else { continue }
            let before = outputs(current)
            current = try await frame(action, "12.5")
            if outputs(current) != before { return initial }
            if fields(current).indices.contains(index), let reset = fields(current)[index].action {
                current = try await frame(reset, "3")
            }
        }
        throw LocalFailure("实时行为未通过：输入已从 3 改为 12.5，显示结果仍未更新。不得等待点击转换按钮。保留输入 State，在 render() 内根据输入直接计算结果，或在 onChange 内同步更新结果。")
    }
}
