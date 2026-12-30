import SwiftUI
import WebKit

struct HTMLProjectSheet: View {
    @EnvironmentObject var chat: LocalChat
    @Environment(\.dismiss) private var dismiss
    @State private var selected: URL?
    @State private var revision = UUID()
    @State private var source = false
    private var files: [URL] { chat.workspace?.htmlFiles ?? [] }
    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if files.isEmpty {
                    ContentUnavailableView("还没有 HTML 页面", systemImage: "doc.text", description: Text("在对话中描述页面，Agent 保存后即可预览。"))
                } else {
                    Picker("页面", selection: $selected) {
                        ForEach(files, id: \.self) { file in Text(file.lastPathComponent).tag(Optional(file)) }
                    }.pickerStyle(.menu).padding(8)
                    Picker("显示", selection: $source) {
                        Text("预览").tag(false)
                        Text("源码").tag(true)
                    }.pickerStyle(.segmented).padding(.horizontal)
                    if let file = selected ?? files.first {
                        if source {
                            ScrollView([.vertical, .horizontal]) {
                                Text((try? String(contentsOf: file, encoding: .utf8)) ?? "无法读取页面")
                                    .font(.system(.footnote, design: .monospaced)).textSelection(.enabled).padding()
                            }
                        } else {
                            HTMLPreview(file: file).id(file.path + revision.uuidString)
                        }
                    }
                }
            }
            .background(Color.pageBackground)
            .navigationTitle("HTML 项目").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("完成") { dismiss() } }
                ToolbarItem(placement: .primaryAction) { Button("刷新", systemImage: "arrow.clockwise") { revision = UUID() } }
            }
            .onAppear { selected = files.first }
        }
    }
}

struct HTMLPreview: UIViewRepresentable {
    let file: URL
    var report: (String) -> Void = { _ in }
    func makeCoordinator() -> Coordinator {
        let handler = Coordinator()
        handler.report = report
        return handler
    }
    func makeUIView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        do { try Self.configure(config, file: file, handler: context.coordinator) }
        catch { context.coordinator.loadingError = error.localizedDescription }
        let web = WKWebView(frame: .zero, configuration: config)
        web.navigationDelegate = context.coordinator
        return web
    }
    static func configure(_ config: WKWebViewConfiguration, file: URL, handler: Coordinator) throws {
        let root = file.deletingLastPathComponent().deletingLastPathComponent()
        guard let id = UUID(uuidString: root.lastPathComponent) else { throw LocalFailure("应用目录无效") }
        let project = try CodingWorkspace(id: id, base: root.deletingLastPathComponent())
        guard try project.file(file.lastPathComponent).standardizedFileURL == file.standardizedFileURL else {
            throw LocalFailure("无效的应用文件")
        }
        handler.project = project
        config.userContentController.addScriptMessageHandler(handler, contentWorld: .page, name: "appStore")
        let json = String(decoding: try JSONEncoder().encode(project.storedValues()), as: UTF8.self)
        let quoted = String(decoding: try JSONEncoder().encode(json), as: UTF8.self)
        let script = """
        (() => {
          const items = new Map(Object.entries(JSON.parse(\(quoted))));
          function update(action,key='',value=null) {
            key = String(key);
            if (action === 'set') items.set(key,value);
            if (action === 'remove') items.delete(key);
            if (action === 'clear') items.clear();
            return window.webkit.messageHandlers.appStore.postMessage({action,key,value});
          }
          const local = {
            get length(){return items.size},
            key(i){return Array.from(items.keys())[i] ?? null},
            getItem(k){return items.get(String(k)) ?? null},
            setItem(k,v){update('set',k,String(v)).catch(console.error)},
            removeItem(k){update('remove',k).catch(console.error)},
            clear(){update('clear').catch(console.error)}
          };
          Object.defineProperty(window,'localStorage',{value:new Proxy(local,{
            get(t,k){return k in t ? t[k] : items.get(k)},
            set(t,k,v){t.setItem(k,v); return true},
            deleteProperty(t,k){t.removeItem(k); return true}
          })});
          window.App = {storage:{
            async get(k){return JSON.parse(local.getItem(k))},
            async set(k,v){return update('set',k,JSON.stringify(v))},
            async remove(k){return update('remove',k)}
          }};
        })();
        """
        config.userContentController.addUserScript(WKUserScript(source: script, injectionTime: .atDocumentStart, forMainFrameOnly: true))
    }
    static func document(_ file: URL) throws -> String {
        let policy = "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; frame-src 'none'; form-action 'none'; base-uri 'none'\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        let html = try String(contentsOf: file, encoding: .utf8)
        if let head = html.range(of: "<head\\b[^>]*>", options: [.regularExpression, .caseInsensitive]) {
            return String(html[..<head.upperBound]) + policy + String(html[head.upperBound...])
        }
        // Preserve standards mode, even when the generated page omits a head.
        if let type = html.range(of: "<!doctype[^>]*>", options: [.regularExpression, .caseInsensitive]) {
            return String(html[..<type.upperBound]) + policy + String(html[type.upperBound...])
        }
        return "<!doctype html>" + policy + html
    }
    func updateUIView(_ web: WKWebView, context: Context) {
        guard context.coordinator.file != file else { return }
        context.coordinator.file = file
        if let error = context.coordinator.loadingError {
            web.loadHTMLString("<p>无法加载应用存储</p>", baseURL: nil)
            DispatchQueue.main.async { context.coordinator.report(error) }
            return
        }
        do { web.loadHTMLString(try Self.document(file), baseURL: nil) }
        catch { web.loadHTMLString("<p>无法读取页面</p>", baseURL: nil) }
    }
    final class Coordinator: NSObject, WKNavigationDelegate, WKScriptMessageHandlerWithReply {
        var report: (String) -> Void = { _ in }
        var project: CodingWorkspace?
        var loadingError: String?
        func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage,
                                   replyHandler: @escaping (Any?, String?) -> Void) {
            guard message.frameInfo.isMainFrame, let project,
                  let body = message.body as? [String: Any], let key = body["key"] as? String,
                  let action = body["action"] as? String else { replyHandler(nil, "存储请求无效"); return }
            do {
                try project.changeStorage(action, key: key, value: body["value"] as? String)
                replyHandler(true, nil)
            } catch {
                report(error.localizedDescription)
                replyHandler(nil, error.localizedDescription)
            }
        }
        var file: URL?
        func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction,
                     decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
            let url = navigationAction.request.url
            decisionHandler(url?.scheme == "about" ? .allow : .cancel)
        }
    }
}

#if DEBUG
@MainActor
final class PreviewVerifier: NSObject, WKNavigationDelegate {
    private var loaded = false
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { loaded = true }
    static func check(_ file: URL) async -> [String: Any] {
        let delegate = PreviewVerifier()
        let config = WKWebViewConfiguration(); config.websiteDataStore = .nonPersistent()
        let web = WKWebView(frame: CGRect(x: 0, y: 0, width: 390, height: 600), configuration: config)
        web.navigationDelegate = delegate
        do {
            web.loadHTMLString(try HTMLPreview.document(file), baseURL: nil)
            for _ in 0..<100 {
                if delegate.loaded { break }
                try await Task.sleep(for: .milliseconds(100))
            }
            guard delegate.loaded else { return ["passed": false, "error": "Preview load timeout"] }
            let before = try await web.evaluateJavaScript("document.querySelector('button')?.textContent || ''") as? String ?? ""
            _ = try await web.evaluateJavaScript("document.querySelector('button')?.click(); true")
            let after = try await web.evaluateJavaScript("document.body.innerText") as? String ?? ""
            return ["passed": before.contains("再点我") && after.contains("你好"), "button": before, "afterClick": after, "file": file.lastPathComponent]
        } catch { return ["passed": false, "error": error.localizedDescription] }
    }
}
#endif
