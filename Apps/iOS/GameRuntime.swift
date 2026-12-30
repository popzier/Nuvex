import SwiftUI
import WebKit

@MainActor enum GameProject {
    static let runtime = "web-game"
    static func prepare(_ project: CodingWorkspace, sample: Bool = true) throws {
        guard let template = Bundle.main.resourceURL?.appendingPathComponent(sample ? "Starter" : "ProjectStarter"),
              FileManager.default.fileExists(atPath:template.path) else { throw LocalFailure("缺少游戏模板") }
        guard let scan = FileManager.default.enumerator(atPath:template.path) else { throw LocalFailure("无法读取游戏模板") }
        for case let path as String in scan {
            let file = template.appendingPathComponent(path)
            guard (try? file.resourceValues(forKeys:[.isRegularFileKey]).isRegularFile) == true else { continue }
            let target = try project.file(path)
            try FileManager.default.createDirectory(at:target.deletingLastPathComponent(),withIntermediateDirectories:true)
            if !FileManager.default.fileExists(atPath:target.path) { try FileManager.default.copyItem(at:file,to:target) }
        }
    }
}

struct GamePreview: UIViewRepresentable {
    let project: CodingWorkspace
    var report: (String) -> Void = { _ in }
    func makeCoordinator() -> GameHost { GameHost(project:project,validation:false,report:report) }
    func makeUIView(context: Context) -> WKWebView { context.coordinator.makeWebView() }
    func updateUIView(_ web: WKWebView, context: Context) {
        if web.url == nil { context.coordinator.load(web) }
    }
    static func dismantleUIView(_ web: WKWebView, coordinator: GameHost) {
        web.stopLoading()
        web.configuration.userContentController.removeAllScriptMessageHandlers()
        web.navigationDelegate = nil
        web.loadHTMLString("",baseURL:nil)
    }
}

@MainActor final class GameHost: NSObject, WKURLSchemeHandler, WKNavigationDelegate, WKScriptMessageHandlerWithReply {
    let project: CodingWorkspace
    let validation: Bool
    let report: (String) -> Void
    private(set) var errors = [String]()
    private(set) var loaded = false
    private var stored: [String:String]
    init(project:CodingWorkspace,validation:Bool,report:@escaping(String)->Void = {_ in}) {
        self.project = project; self.validation = validation; self.report = report
        stored = (try? project.storedValues()) ?? [:]
    }
    private var origin: String { "nuvexgame://" + project.root.lastPathComponent.lowercased() }
    func makeWebView() -> WKWebView {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        config.allowsInlineMediaPlayback = true
        config.setURLSchemeHandler(self,forURLScheme:"nuvexgame")
        config.userContentController.addScriptMessageHandler(self,contentWorld:.page,name:"gameHost")
        config.userContentController.addUserScript(WKUserScript(source:hostScript(),injectionTime:.atDocumentStart,forMainFrameOnly:true))
        let web = WKWebView(frame:CGRect(x:0,y:0,width:390,height:650),configuration:config)
        web.navigationDelegate = self
        web.isOpaque = false
        web.backgroundColor = .clear
        web.scrollView.contentInsetAdjustmentBehavior = .never
        web.scrollView.isScrollEnabled = true
        return web
    }
    private func hostScript() -> String {
        let json = String(decoding:(try? JSONEncoder().encode(stored)) ?? Data("{}".utf8),as:UTF8.self)
        return """
        (()=>{
          const values = new Map(Object.entries(\(json)));
          const errors=[];let frames=0,draws=0;
          const fail=e=>{const s=String(e?.message||e);if(errors.length<20){errors.push(s);window.webkit.messageHandlers.gameHost.postMessage({action:'error',text:s}).catch(()=>{})}};
          const originalError=console.error.bind(console);
          console.error=(...args)=>{fail(args.map(x=>String(x)).join(' '));originalError(...args)};
          const get=HTMLCanvasElement.prototype.getContext,contexts=new WeakSet();
          HTMLCanvasElement.prototype.getContext=function(...args){const ctx=get.apply(this,args);if(ctx && /^webgl/.test(args[0]) && !contexts.has(ctx)){contexts.add(ctx);for(const name of ['drawArrays','drawElements','drawArraysInstanced','drawElementsInstanced']){if(ctx[name]){const draw=ctx[name].bind(ctx);ctx[name]=(...values)=>{draws++;return draw(...values)}}}}return ctx};
          addEventListener('error',e=>fail(e.message||('资源载入失败 '+(e.target?.src||e.target?.href||''))),true);
          addEventListener('unhandledrejection',e=>fail(e.reason));
          const raf=requestAnimationFrame.bind(window);
          window.requestAnimationFrame=fn=>raf(t=>{frames++;fn(t)});
          window.__nuvexGameReport=()=>({errors,frames,draws,ready:document.readyState==='complete',canvases:[...document.querySelectorAll('canvas')].map(c=>({width:c.width,height:c.height,webgl:!!(c.getContext('webgl2')||c.getContext('webgl'))})),title:document.title,text:document.body?.innerText.slice(0,2000)||''});
          const local={get length(){return values.size},key:i=>[...values.keys()][i]??null,getItem:k=>values.get(String(k))??null,
            setItem(k,v){k=String(k);v=String(v);values.set(k,v);window.webkit.messageHandlers.gameHost.postMessage({action:'set',key:k,value:v}).catch(fail)},
            removeItem(k){k=String(k);values.delete(k);window.webkit.messageHandlers.gameHost.postMessage({action:'remove',key:k}).catch(fail)},
            clear(){values.clear();window.webkit.messageHandlers.gameHost.postMessage({action:'clear',key:''}).catch(fail)}};
          Object.defineProperty(window,'localStorage',{value:new Proxy(local,{get:(t,k)=>k in t?t[k]:values.get(k),set:(t,k,v)=>{t.setItem(k,v);return true},deleteProperty:(t,k)=>{t.removeItem(k);return true},ownKeys:()=>[...values.keys()],getOwnPropertyDescriptor:(t,k)=>values.has(k)?{value:values.get(k),writable:true,enumerable:true,configurable:true}:Reflect.getOwnPropertyDescriptor(t,k)})});
          addEventListener('pagehide',()=>{try{document.querySelectorAll('audio,video').forEach(x=>x.pause())}catch{}});
        })();
        """
    }
    func load(_ web: WKWebView) {
        do {
            let entry = try project.app().entry
            guard let url = URL(string:origin + "/" + entry) else { throw LocalFailure("游戏入口无效") }
            web.load(URLRequest(url:url))
        } catch { record(error.localizedDescription) }
    }
    private func record(_ text:String) {
        let detail = String(text.prefix(1000))
        if errors.count < 20 { errors.append(detail) }
        report(detail)
    }
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { loaded = true }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) { record(error.localizedDescription) }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) { record(error.localizedDescription) }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { record("游戏渲染进程已退出，请重新加载") }
    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction, decisionHandler:@escaping(WKNavigationActionPolicy)->Void) {
        let url = navigationAction.request.url
        let allowed = url?.scheme == "nuvexgame" && url?.host == project.root.lastPathComponent.lowercased()
        if allowed, navigationAction.targetFrame?.isMainFrame == true {
            let scripts = webView.configuration.userContentController
            scripts.removeAllUserScripts()
            scripts.addUserScript(WKUserScript(source:hostScript(),injectionTime:.atDocumentStart,forMainFrameOnly:true))
        }
        decisionHandler(allowed ? .allow : .cancel)
    }
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage, replyHandler:@escaping(Any?,String?)->Void) {
        guard message.frameInfo.isMainFrame, let body = message.body as? [String:Any], let action = body["action"] as? String else { replyHandler(nil,"无效游戏消息"); return }
        if action == "error" { record(body["text"] as? String ?? "游戏脚本错误"); replyHandler(true,nil); return }
        guard ["set","remove","clear"].contains(action), let key = body["key"] as? String else { replyHandler(nil,"无效存储操作"); return }
        do {
            var next = stored
            if action == "set" {
                guard let value = body["value"] as? String else { throw LocalFailure("存档值无效") }
                next[key] = value
            } else if action == "remove" { next.removeValue(forKey:key) }
            else { next = [:] }
            guard try JSONEncoder().encode(next).count <= 2_000_000 else { throw LocalFailure("游戏存档超过 2 MB") }
            if !validation { try project.changeStorage(action,key:key,value:body["value"] as? String) }
            stored = next
            replyHandler(true,nil)
        } catch { record(error.localizedDescription);replyHandler(nil,error.localizedDescription) }
    }
    static func engineFile(_ relative:String) throws -> URL {
        guard let root = Bundle.main.resourceURL?.appendingPathComponent("three").resolvingSymlinksInPath(),
              !relative.split(separator:"/").contains("..") else { throw LocalFailure("无效引擎资源路径") }
        let file = root.appendingPathComponent(relative).resolvingSymlinksInPath()
        guard file.path.hasPrefix(root.path + "/") else { throw LocalFailure("无效引擎资源路径") }
        return file
    }
    func webView(_ webView: WKWebView, stop urlSchemeTask: WKURLSchemeTask) {}
    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        do {
            guard let url = task.request.url, url.host == project.root.lastPathComponent.lowercased() else { throw LocalFailure("资源不属于当前游戏") }
            let path = String(url.path.dropFirst())
            let file: URL
            if path.hasPrefix("engine/") {
                file = try Self.engineFile(String(path.dropFirst(7)))
            } else { file = try project.file(path) }
            var data = try Data(contentsOf:file)
            let ext = file.pathExtension.lowercased()
            let mime = ["html":"text/html","js":"application/javascript","mjs":"application/javascript","css":"text/css","json":"application/json","svg":"image/svg+xml","png":"image/png","jpg":"image/jpeg","jpeg":"image/jpeg","webp":"image/webp","wasm":"application/wasm","woff":"font/woff","woff2":"font/woff2","ttf":"font/ttf","otf":"font/otf","mp3":"audio/mpeg","ogg":"audio/ogg","wav":"audio/wav","gltf":"model/gltf+json","glb":"model/gltf-binary" ][ext] ?? "application/octet-stream"
            if ext == "html", let text = String(data:data,encoding:.utf8) {
                let imports = "<script type=\"importmap\">{\"imports\":{\"three\":\"/engine/build/three.module.min.js\",\"three/addons/\":\"/engine/examples/jsm/\",\"three/src/\":\"/engine/src/\",\"three/webgpu\":\"/engine/build/three.webgpu.js\",\"three/tsl\":\"/engine/build/three.tsl.js\"}}</script>"
                let head = text.range(of:"<head\\b[^>]*>",options:[.regularExpression,.caseInsensitive])
                let insert = text.lowercased().contains("importmap") ? "" : imports
                let document = head.map { String(text[..<$0.upperBound]) + insert + String(text[$0.upperBound...]) } ?? "<!doctype html><head>" + insert + "</head>" + text
                data = Data(document.utf8)
            }
            let policy = "default-src 'self' nuvexgame: data: blob:; script-src 'self' nuvexgame: 'unsafe-inline' 'unsafe-eval' blob:; style-src 'self' nuvexgame: 'unsafe-inline'; connect-src 'self' nuvexgame: data: blob:; frame-src 'none'; form-action 'none'"
            let response = HTTPURLResponse(url:url,statusCode:200,httpVersion:nil,headerFields:["Content-Type":mime,"Access-Control-Allow-Origin":"*","Cache-Control":"no-store","Content-Security-Policy":policy])!
            task.didReceive(response);task.didReceive(data);task.didFinish()
        } catch {
            record("资源加载失败：" + (task.request.url?.path ?? "") + " · " + error.localizedDescription)
            task.didFailWithError(error)
        }
    }
}

@MainActor enum GameVerifier {
    private static func evaluate(_ web: WKWebView,_ script:String, async:Bool=false) async throws -> Any {
        try Task.checkCancellation()
        return try await withCheckedThrowingContinuation { continuation in
            var finished = false
            let timeout = Task { @MainActor in
                do { try await Task.sleep(for:.seconds(4)) } catch { return }
                guard !finished else { return }
                finished = true
                continuation.resume(throwing:LocalFailure("游戏脚本执行超时，请检查循环或未完成的 Promise"))
            }
            func complete(_ result:Result<Any,Error>) {
                guard !finished else { return }
                finished = true;timeout.cancel();continuation.resume(with:result)
            }
            if async {
                web.callAsyncJavaScript(script,arguments:[:],in:nil,in:.page,completionHandler:{ result in complete(result) })
            } else {
                web.evaluateJavaScript(script) { value,error in
                    if let error { complete(.failure(error)) }
                    else { complete(.success(value ?? NSNull())) }
                }
            }
        }
    }
    static func check(_ project:CodingWorkspace,require3D:Bool=false,script:String?=nil) async throws -> [String:Any] {
        let host = GameHost(project:project,validation:true)
        let web = host.makeWebView()
        let root = UIApplication.shared.connectedScenes.compactMap{$0 as? UIWindowScene}.flatMap(\.windows).first(where:{$0.isKeyWindow})?.rootViewController?.view
        web.frame = CGRect(x:-1000,y:0,width:390,height:650)
        root?.addSubview(web)
        defer { web.stopLoading();web.configuration.userContentController.removeAllScriptMessageHandlers();web.removeFromSuperview() }
        host.load(web)
        var started = false
        for _ in 0..<120 {
            try Task.checkCancellation()
            try await Task.sleep(for:.milliseconds(100))
            if let error = host.errors.first { throw LocalFailure(error) }
            guard host.loaded else { continue }
            guard let report = try await evaluate(web,"window.__nuvexGameReport?.()") as? [String:Any] else { continue }
            if let error = (report["errors"] as? [String])?.first { throw LocalFailure(error) }
            let canvases = report["canvases"] as? [[String:Any]] ?? []
            let frames = report["frames"] as? Int ?? 0
            let draws = report["draws"] as? Int ?? 0
            let webgl = canvases.contains { $0["webgl"] as? Bool == true && ($0["width"] as? Int ?? 0) > 0 }
            if require3D, !started, report["ready"] as? Bool == true, draws == 0 {
                started = true
                _ = try await evaluate(web,"[...document.querySelectorAll('button')].find(b=>/^(开始|开始游戏|开始挑战|start|play)$/i.test(b.textContent.trim()))?.click(); true")
            }
            if report["ready"] as? Bool == true && (!require3D || (webgl && draws > 0)) {
                var result: [String:Any] = ["passed":true,"webgl":webgl,"frames":frames,"draws":draws,"title":report["title"] ?? "","files":project.projectFiles]
                if let script {
                    let checks = try await evaluate(web,script,async:true)
                    if checks as? Bool == false || (checks as? [String:Any])?["passed"] as? Bool == false {
                        throw LocalFailure("游戏自检失败：" + String(describing:checks).prefix(2000))
                    }
                    result["checks"] = checks
                }
                if let error = host.errors.first { throw LocalFailure(error) }
                return result
            }
        }
        throw LocalFailure(require3D ? "没有检测到 WebGL 画面，请检查模块、摄像机和渲染调用" : "游戏未完成加载")
    }
}
