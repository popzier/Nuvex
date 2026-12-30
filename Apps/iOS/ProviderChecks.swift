#if DEBUG && targetEnvironment(simulator)
import Foundation
import UIKit
import WebKit

final class BackgroundProviderFixture: URLProtocol {
    override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "background.fixture.invalid" }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    private var stopped = false
    override func stopLoading() { stopped = true }
    override func startLoading() {
        let response = Data(#"{"choices":[{"finish_reason":"stop","message":{"content":"后台返回成功"}}]}"#.utf8)
        DispatchQueue.main.asyncAfter(deadline: .now() + 4) { [weak self] in
            guard let self, !self.stopped, let url = self.request.url else { return }
            self.client?.urlProtocol(self,didReceive:HTTPURLResponse(url:url,statusCode:200,httpVersion:nil,headerFields:nil)!,cacheStoragePolicy:.notAllowed)
            self.client?.urlProtocol(self,didLoad:response)
            self.client?.urlProtocolDidFinishLoading(self)
        }
    }
}

extension LocalChat {
    func beginBackgroundCheck() throws {
        var profile = APIProfile(openAI:false)
        profile.base = "https://background.fixture.invalid"
        profile.model = "background-fixture"
        try saveProfile(profile,key:"fixture-only")
        choose(.api(profile.id))
        open(Conversation(coding:false))
        draft = "后台回归测试"
        send()
    }
}

// Simulator-only integration fixture. All network calls are intercepted, including failures.
final class ProviderFixture: URLProtocol {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}
    override func startLoading() {
        if let url = request.url, url.absoluteString == "https://fixture.invalid/data",
           request.httpMethod == "GET", request.value(forHTTPHeaderField:"Authorization") == nil {
            client?.urlProtocol(self, didReceive: HTTPURLResponse(url:url,statusCode:200,httpVersion:nil,headerFields:nil)!, cacheStoragePolicy:.notAllowed)
            client?.urlProtocol(self, didLoad: Data(#"{"name":"Apple"}"#.utf8))
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        let post = request.url?.absoluteString == "https://fixture.invalid/submit" && request.httpMethod == "POST"
        guard let url = request.url, url.host == "fixture.invalid",
              request.value(forHTTPHeaderField:"Authorization") == (post ? nil : "Bearer fixture-only") else {
            client?.urlProtocol(self, didFailWithError: URLError(.userAuthenticationRequired)); return
        }
        let data: Data
        if let stream = request.httpBodyStream {
            stream.open()
            defer { stream.close() }
            var received = Data()
            var buf = [UInt8](repeating:0,count:4096)
            while true {
                let n = stream.read(&buf,maxLength:4096)
                if n <= 0 { break }
                received.append(contentsOf:buf.prefix(n))
            }
            data = received
        } else { data = request.httpBody ?? Data() }
        let json = (try? JSONSerialization.jsonObject(with:data)) as? [String:Any]
        if post, json?["cups"] as? Int == 2, request.value(forHTTPHeaderField:"Content-Type") == "application/json" {
            client?.urlProtocol(self,didReceive:HTTPURLResponse(url:url,statusCode:201,httpVersion:nil,headerFields:nil)!,cacheStoragePolicy:.notAllowed)
            client?.urlProtocol(self,didLoad:Data(#"{"ok":"posted"}"#.utf8))
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        let responses = url.path == "/v1/responses"
        let messages = json?[responses ? "input" : "messages"] as? [[String:String]]
        let code = messages?.last?["content"]?.contains("function render()") == true
        let appCall = messages?.last?["content"] == "Translate Apple"
        let expected = code || appCall ? 1 : responses ? 3 : 5
        let turns = json?[responses ? "input" : "messages"] as? [[String:Any]]
        let parts = turns?.last?["content"] as? [[String:Any]]
        let imageParts = parts?.filter { $0["type"] as? String == (responses ? "input_image" : "image_url") } ?? []
        let validPhoto = imageParts.count == (responses ? 1 : 2)
            && parts?.count == (responses ? 1 : 3)
            && turns?.last?["role"] as? String == "user"
            && turns?.dropLast().allSatisfy { $0["content"] is String } == true
            && (responses || (parts?.first?["type"] as? String == "text" && parts?.first?["text"] as? String == "比较图片"))
            && imageParts.allSatisfy { part in
                let url = responses ? part["image_url"] as? String : (part["image_url"] as? [String:String])?["url"]
                let prefix = "data:image/jpeg;base64,"
                guard let url, url.hasPrefix(prefix), let jpeg = Data(base64Encoded: String(url.dropFirst(prefix.count))) else { return false }
                return UIImage(data: jpeg) != nil
            }
        let valid = (validPhoto || (messages?.count == expected && messages?.last?["role"] == "user"))
            && (responses ? json?["store"] as? Bool == false : url.path == "/v1/chat/completions")
            && json?["model"] as? String == "fixture"
        let prompt = messages?.last?["content"] ?? ""
        let withSDK = ["[SDK core]", "[SDK design]", "页面构图"].allSatisfy { prompt.contains($0) }
        let loaded = ["[SDK http]", "[SDK ai]", "[SDK navigation]", "[SDK async]"].allSatisfy { prompt.contains($0) }
        let requestDocs = #"{"tool":"read_sdk","arguments":{"sections":["http","ai","navigation"]}}"#
        let reply = code && withSDK && !loaded ? requestDocs : code && withSDK ? """
        // @icon star.fill rose
        const answer=State("answer","start")
        async function lookup(){
          try {
            const fruit=await HTTP.get("https://fixture.invalid/data")
            answer.value=await AI.chat({prompt:"Translate "+fruit.name})
            Navigation.push("详情",{name:fruit.name})
          } catch(e) { answer.value=e.message }
        }
        function render(){return Navigation({
          home:()=>VStack([Text(answer.value),Button("查询",lookup)]),
          "详情":p=>Text(p.name+":"+answer.value)
        })}
        """ : "OK"
        let object: [String:Any] = responses
            ? ["status":"completed", "output":[["type":"reasoning"],["type":"message","content":[["type":"output_text","text":reply]]]]]
            : ["choices":[["message":["role":"assistant","content":reply]]]]
        let result = HTTPURLResponse(url:url,statusCode:valid ? 200 : 400,httpVersion:nil,headerFields:nil)!
        client?.urlProtocol(self,didReceive:result,cacheStoragePolicy:.notAllowed)
        client?.urlProtocol(self,didLoad:try! JSONSerialization.data(withJSONObject:object))
        client?.urlProtocolDidFinishLoading(self)
    }
}

extension LocalChat {
    func checkMac() async {
        let input = URL.cachesDirectory.appendingPathComponent("mac-ticket")
        let report = URL.cachesDirectory.appendingPathComponent("mac-result")
        let before = choice
        do {
            guard pairedMac == nil else { throw LocalFailure("模拟器已有配对") }
            defer { try? forgetMac(); choose(before) }
            try await pairMac(String(contentsOf:input,encoding:.utf8))
            try await refreshMac()
            guard let models = pairedMac?.models.filter({ $0.provider == nil && $0.bytes < 3000000000 }).sorted(by:{ $0.bytes < $1.bytes }),
                  models.count >= 2, PairedMac.saved?.models == pairedMac?.models else { throw LocalFailure("模型列表异常") }
            var providers = Array(models.prefix(2))
            if let codex = pairedMac?.models.first(where:{ $0.id == "relay:codex" && $0.provider == "OpenAI" }) {
                guard let catalog = codex.codex, let option = catalog.models.first,
                      let effort = option.efforts.first(where:{ $0 != option.defaultEffort }) ?? option.efforts.first else {
                    throw LocalFailure("未返回 Codex 模型或推理强度")
                }
                let selection = CodexSelection(model:option.id,effort:effort)
                pairedMac?.codexOverride = selection
                guard PairedMac.saved?.codexOverride == selection else { throw LocalFailure("Codex 设置未保存") }
                providers.append(codex)
            }
            for model in providers {
                choose(.mac(model.id))
                if model.id == "relay:codex" {
                    let previous = conversation
                    let thread = Conversation(coding:false)
                    defer {
                        if let i = history.firstIndex(where:{ $0.id == thread.id }) { erase(IndexSet(integer:i)) }
                        open(previous)
                    }
                    open(thread)
                    draft = "请只用一个数字回答，2 加 3 等于多少？"
                    send()
                    while phase != nil { try await Task.sleep(for:.milliseconds(100)) }
                    guard let msg = conversation.messages.last, msg.answer.contains("5"),
                          msg.activity?.outcome == .completed,
                          msg.activity?.steps.contains(where:{ $0.title.contains("Codex 正在处理请求") }) == true
                    else { throw LocalFailure("Codex 对话进度异常") }
                    continue
                }
                let result = try await appReply("2 + 3 = ? Reply with one number.",model:.mac(model.id))
                guard result.contains("5") else { throw LocalFailure("推理结果异常") }
            }
            try forgetMac()
            guard choice == .unselected, PairedMac.saved == nil else { throw LocalFailure("解除配对失败") }
            choose(before)
            try "PASS iOS pairing, keychain, refresh, \(providers.map(\.name).joined(separator:", ")), AI.chat, forget, restore".write(to:report,atomically:true,encoding:.utf8)
        } catch { try? error.localizedDescription.write(to:report,atomically:true,encoding:.utf8) }
    }

    private func checkFormControls() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        let id = UUID()
        let project = try CodingWorkspace(id: id, base: folder)
        try MiniApp(id: id, name: "表单测试", icon: "").save(in: project)
        let source = """
        const data=State("entry",{kind:"水",day:1700000000000,count:1,note:""})
        function render(){
          const v=data.value
          return VStack([
            Picker("类别",{options:["水","茶"],value:v.kind,onChange:x=>v.kind=x}),
            DatePicker("日期",{value:v.day,onChange:x=>v.day=x}),
            Stepper("杯数",{value:v.count,min:1,max:12,onChange:x=>v.count=x}),
            TextEditor("备注",{value:v.note,onChange:x=>v.note=x}),
            Chart("摄入量",{style:"bar",data:[{label:v.kind,value:v.count*250}]}),
            ActionBar([Button("保存",{disabled:!v.note,onTap:()=>{}})])
          ])
        }
        """
        try project.saveSource(source, name: "main.js")
        let session = AppSession()
        defer { session.close() }
        func wait(_ predicate: () -> Bool) async throws {
            for _ in 0..<100 {
                if let error = session.error { throw LocalFailure(error) }
                if predicate() { return }
                try await Task.sleep(for: .milliseconds(20))
            }
            throw LocalFailure("表单事件或恢复超时")
        }
        session.load(project,chat:self)
        try await wait { session.bar?.children.first?.disabled == true }
        let values: [Any] = ["茶",1700086400000,3,"下午\n两点"]
        for (i, value) in values.enumerated() {
            guard let action = session.node?.children[i].action else { throw LocalFailure("缺少表单事件") }
            session.send(action,value)
            try await wait { session.node?.children[i].value == String(describing:value) }
        }
        session.close()
        session.load(project,chat:self)
        try await wait { session.node != nil }
        guard let fields = session.node?.children, fields.prefix(4).map(\.value) == values.map({String(describing:$0)}),
              fields.last?.points?.first?.label == "茶", fields.last?.points?.first?.value == 750,
              session.bar?.children.first?.disabled == false else { throw LocalFailure("图表或表单持久化失败") }
        for bad in ["Picker('分类',{options:['A','A'],value:'A',onChange:v=>v})",
                    "Stepper('数量',{min:9,max:2,value:4,onChange:v=>v})",
                    "DatePicker('日期',{value:NaN,onChange:v=>v})",
                    "Chart('图表',{data:[{label:'x',value:Infinity}]})",
                    "Chart('图表',{data:Array(367).fill({label:'x',value:1})})"] {
            if (try? await NativeScript.validate("function render(){return " + bad + "}", project:project)) != nil {
                throw LocalFailure("不合法的组件参数未被拒绝")
            }
        }
    }

    private func checkDeviceAPIs() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:root) }
        let id = UUID()
        let project = try CodingWorkspace(id:id,base:root)
        try MiniApp(id:id,name:"服务测试",icon:"").save(in:project)
        let source = """
        const ticks=State("ticks",0), photo=State("photo",""), msg=State("msg","")
        function start(){
          const canceled=Timer.setTimeout(()=>ticks.value=99,100)
          Timer.clear(canceled)
          const id=Timer.setInterval(()=>{
            if (++ticks.value===2) {
              Timer.clear(id)
              Timer.setTimeout(()=>ticks.value++,100)
            }
          },120)
          for(let i=0;i<5;i++) Storage.put("log",{id:String(i),n:i,ok:i%2===0})
          Storage.put("log",{id:"2",n:3,ok:true})
          Storage.remove("log","1")
        }
        const actionsList=[
          ()=>HTTP.post("https://fixture.invalid/submit",{cups:2}),
          ()=>Notification.schedule({id:"tea",title:"喝水",hour:9,minute:30}),
          ()=>Notification.cancel("tea"),()=>Location.current(),
          ()=>Location.nearby("咖啡",{latitude:31,longitude:121}),
          ()=>Photo.capture(),async()=>{photo.value=await Photo.pick();return "saved"}
        ]
        function render(){
          const page=Storage.query("log",{where:{ok:true},orderBy:"n",desc:true,offset:1,limit:1})
          return VStack([Text([ticks.value,page[0]?.n,Storage.get("log","1"),Storage.query("log").length].join(":")),
            Text(msg.value), Button("开始",start),
            ...actionsList.map((fn,i)=>Button(String(i),async()=>{
              try{const r=await fn();msg.value=r.ok || r}catch(e){msg.value=e.message}
            })),!!photo.value && Photo.image(photo.value)])
        }
        """
        try project.saveSource(source,name:"main.js")
        let session = AppSession()
        defer { session.close() }
        func wait(_ label:String,_ test:()->Bool) async throws {
            for _ in 0..<200 {
                if let error = session.error ?? session.notice { throw LocalFailure(label + error) }
                if test() { return }
                try await Task.sleep(for:.milliseconds(20))
            }
            throw LocalFailure("等待超时 " + label + (session.node?.children.first?.text ?? ""))
        }
        func press(_ label:String) throws {
            guard let a = session.node?.children.first(where:{$0.type == "Button" && $0.text == label})?.action else {
                throw LocalFailure("缺少测试事件 " + label)
            }
            session.send(a)
        }
        session.load(project,chat:self)
        try await wait("初始") { session.node != nil }
        session.setForeground(false)
        try press("开始")
        try await wait("查询") { session.node?.children.first?.text == "0:3::4" }
        try await Task.sleep(for:.milliseconds(220))
        guard session.node?.children.first?.text == "0:3::4" else { throw LocalFailure("后台计时器没有暂停") }
        session.setForeground(true)
        try await wait("计时器") { session.node?.children.first?.text == "3:3::4" }
        try press("0")
        try await wait("POST") { session.permission?.content.contains("cups") == true }
        session.respond(true)
        try await wait("POST 回包") { session.node?.children[1].text == "posted" }
        let kinds: [AppRequest.Kind] = [.notify,.cancelNotification,.location,.nearby,.photo,.photo]
        for (index,kind) in kinds.enumerated() {
            try press(String(index+1))
            try await wait("授权 " + kind.rawValue) { session.permission?.request.kind == kind }
            if index == kinds.count-1 {
                let image = UIGraphicsImageRenderer(size:CGSize(width:60,height:40)).image { context in
                    UIColor.blue.setFill(); context.fill(CGRect(x:0,y:0,width:60,height:40))
                }
                session.respond(true,image:image)
                try await wait("照片") { session.node?.children.last?.type == "PhotoImage" }
            } else {
                session.respond(false)
                try await wait("拒绝") { !session.waiting && session.node?.children[1].text == "用户拒绝了请求" }
            }
        }
        session.load(project,chat:self)
        try await wait("恢复集合和照片") { session.node?.children.first?.text == "3:3::4" && session.node?.children.last?.type == "PhotoImage" }
        let other = try CodingWorkspace(id:UUID(),base:root)
        guard let token = session.node?.children.last?.text,
              let file = ProjectPhoto.file(token,in:project), UIImage(contentsOfFile:file.path) != nil,
              ProjectPhoto.file("../storage.json",in:project) == nil,
              let missing = ProjectPhoto.file(token,in:other), !FileManager.default.fileExists(atPath:missing.path),
              LocalReminder.prefix(project) != LocalReminder.prefix(other),
              (try? LocalReminder.parse(#"{"id":"x","title":"x","seconds":0}"#)) == nil,
              (try? PlacePoint.parse(#"{"latitude":99,"longitude":0}"#)) == nil,
              (try? AppRequest(kind:.post,text:"https://fixture.invalid",system:String(repeating:"1",count:64001)).networkRequest()) == nil
        else { throw LocalFailure("服务边界检查失败") }
    }

    private func checkAppPolicies() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:root) }
        let project = try CodingWorkspace(id:UUID(),base:root)
        let other = try CodingWorkspace(id:UUID(),base:root)
        let manifest = MiniApp(id:UUID(uuidString:project.root.lastPathComponent)!,name:"授权检查",icon:"")
        try manifest.save(in:project)
        let credential = AppServiceSettings.Credential(name:"fixture",host:"fixture.invalid",header:"Authorization",bearer:true)
        try AppServiceSettings.validate(credential)
        try APIKeyStore.write("private-fixture",for:credential.id)
        defer { try? APIKeyStore.write("",for:credential.id) }
        var settings = AppServiceSettings()
        settings.credentials = [credential]
        try settings.save(project,notify:false)
        var request = AppRequest(kind:.http,text:"https://fixture.invalid/data",system:"")
        request.options = .init(auth:"fixture")
        let network = try request.networkRequest(project:project)
        guard network.value(forHTTPHeaderField:"Authorization") == "Bearer private-fixture",
              (try? request.networkRequest(project:other)) == nil else { throw LocalFailure("鉴权隔离异常") }
        request = AppRequest(kind:.http,text:"https://other.invalid/data",system:"")
        request.options = .init(auth:"fixture")
        guard (try? request.networkRequest(project:project)) == nil,
              !(String(decoding:try Data(contentsOf:project.root.appendingPathComponent("services.json")),as:UTF8.self)).contains("private-fixture") else {
            throw LocalFailure("密钥域名绑定或存储异常")
        }
        let source = """
        const v=State("response","")
        function render(){return VStack([Text(v.value),Button("读取",async()=>{
          v.value="waiting";try{v.value=(await HTTP.get("https://fixture.invalid/data")).name}catch(e){v.value=e.message}
        })])}
        """
        try project.saveSource(source,name:"main.js")
        let session = AppSession()
        defer { session.close() }
        func wait(_ label:String,_ predicate:()->Bool) async throws {
            for _ in 0..<150 {
                if let error = session.error { throw LocalFailure(error) }
                if predicate() { return }
                try await Task.sleep(for:.milliseconds(20))
            }
            throw LocalFailure("授权验证超时 " + label)
        }
        func start() async throws {
            session.load(project,chat:self)
            try await wait("页面") { session.node != nil }
            guard let action = session.node?.children.last?.action else { throw LocalFailure("缺少读取事件") }
            session.send(action)
        }
        try await start()
        try await wait("首次确认") { session.permission != nil }
        session.respond(true,remember:true)
        try await wait("首次返回") { session.node?.children.first?.text == "Apple" }
        try await start()
        try await wait("记住允许") { session.node?.children.first?.text == "Apple" && !session.waiting }
        guard session.permission == nil else { throw LocalFailure("重复要求授权") }
        settings = try .load(project)
        settings.rules[0].decision = .deny
        try settings.save(project,notify:false)
        try await start()
        try await wait("记住拒绝") { session.node?.children.first?.text == "用户拒绝了请求" && !session.waiting }
        settings.rules = []
        try settings.save(project,notify:false)
        try await start()
        try await wait("撤销后询问") { session.permission != nil }
        session.cancel()
        try await wait("撤销待处理请求") { !session.waiting }
        guard try AppServiceSettings.load(other).rules.isEmpty else { throw LocalFailure("权限跨应用污染") }
    }

    private func checkChatPhotos(_ profile: APIProfile) async throws {
        let sample = UIGraphicsImageRenderer(size: CGSize(width: 640, height: 80)).pngData { ctx in
            UIColor.white.setFill()
            ctx.fill(CGRect(x: 0, y: 0, width: 640, height: 80))
            ("Nuvex" as NSString).draw(at: CGPoint(x: 20, y: 10), withAttributes: [.font: UIFont.systemFont(ofSize: 48), .foregroundColor: UIColor.black])
        }
        let first = try await ChatPhoto.prepare(sample)
        guard try await ChatPhoto.text(in: [first]).localizedCaseInsensitiveContains("Nuvex") else {
            throw LocalFailure("图片文字识别异常")
        }
        let thread = Conversation(coding: false)
        let project = try CodingWorkspace(id: thread.id)
        defer {
            if let i = history.firstIndex(where: { $0.id == thread.id }) { erase(IndexSet(integer: i)) }
        }
        open(thread)
        draftImages = [first]
        choose(.unselected)
        send()
        guard conversation.messages.isEmpty, draftImages.count == 1, error != nil else { throw LocalFailure("图片误发") }
        error = nil
        open(thread)
        guard draftImages.isEmpty else { throw LocalFailure("图片草稿跨对话") }
        for format in [APIProfile.Format.responses, .chat] {
            var fixture = profile
            fixture.format = format
            try saveProfile(fixture, key: "fixture-only")
            draftImages = [try await ChatPhoto.prepare(sample)]
            if format == .chat {
                draftImages.append(first)
                draft = "比较图片"
            }
            let ids = draftImages.map(\.id)
            send()
            while phase != nil { try await Task.sleep(for: .milliseconds(30)) }
            let saved = LocalChat().history.first { $0.id == thread.id }
            guard draftImages.isEmpty, saved?.title == "图片对话", let message = saved?.messages.last,
                  message.imageIDs == ids, message.answer == "OK",
                  try Data(contentsOf: project.chatPhotos.appendingPathComponent(ids[0].uuidString + ".jpg")) == first.jpeg
            else { throw LocalFailure("图片发送或历史恢复异常 " + format.rawValue) }
        }
        guard let index = history.firstIndex(where: { $0.id == thread.id }) else { throw LocalFailure("图片对话丢失") }
        erase(IndexSet(integer: index))
        guard !FileManager.default.fileExists(atPath: project.chatPhotos.path) else { throw LocalFailure("清除图片失败") }
    }

    private func checkAPISkillWorkflows() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:root) }
        let catalog = try APISkillCatalog.bundled()
        let gameSection = catalog.document(.game).sections.first(where:{$0.id == "game"})!.body
        let gameCode = gameSection.components(separatedBy:"```js")[1].components(separatedBy:"```")[0]
        let appCode = "const n=State('n',0);function render(){return VStack([Text(n.value),Button('增加',()=>n.value++)])}"
        for mode in ["app","game","switch","edit"] {
            let id = UUID()
            let project = try CodingWorkspace(id:id,base:root)
            try MiniApp(id:id,name:"API技能检查",icon:"").save(in:project)
            if mode == "edit" { try project.saveSource("// @api-skill native-game-sdk\n" + gameCode,name:"main.js") }
            let question = mode == "game" ? "创建井字棋小游戏" : mode == "edit" ? "调整重新开始按钮" : "创建计数器"
            var calls = 0
            var statuses = [String]()
            _ = try await PiRuntime().run(question:question,workspace:project,stop:StopSignal(),
                status:{ statuses.append($0) },onWrite:{},infer:{ prompt in
                    calls += 1
                    if mode == "switch" && calls == 1 {
                        guard prompt.contains("[API Skill native-app-sdk]") else { throw LocalFailure("应用技能未加载") }
                        return #"{"tool":"read_skill","arguments":{"name":"native-game-sdk"}}"#
                    }
                    let game = mode != "app"
                    guard prompt.contains("[API Skill " + (game ? "native-game-sdk" : "native-app-sdk") + "]"),
                          game ? prompt.contains("[SDK game]") : !prompt.contains("[SDK game]") else {
                        throw LocalFailure("技能路由或按需章节异常 " + mode)
                    }
                    return "// @icon star.fill rose\n" + (game ? gameCode : appCode)
                })
            let saved = try project.execute("read_file",args:["path":"main.js"])
            let expected = mode == "app" ? "native-app-sdk" : "native-game-sdk"
            guard saved.hasPrefix("// @api-skill " + expected),
                  saved.components(separatedBy:"// @api-skill ").count == 2,
                  calls == (mode == "switch" ? 2 : 1),
                  statuses.contains(where:{$0.hasPrefix("交互检查通过")}) else { throw LocalFailure("API skill 生成或保存失败") }
        }
    }

    func checkGameWorkspace() async {
        let report = URL.cachesDirectory.appendingPathComponent("game-check.txt")
        do { try await verifyGameWorkspace();try "PASS WebGL, ES modules, GLTF assets, Three.js addons, game project tools, Pi repair, storage isolation, save/reopen".write(to:report,atomically:true,encoding:.utf8) }
        catch { try? error.localizedDescription.write(to:report,atomically:true,encoding:.utf8) }
    }
    private func verifyGameWorkspace() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:root) }
        let id = UUID(), project = try CodingWorkspace(id:UUID(),base:root)
        try MiniApp(id:UUID(uuidString:project.root.lastPathComponent)!,name:"3D 测试",icon:"",entry:"index.html",runtime:GameProject.runtime).save(in:project)
        try GameProject.prepare(project)
        let blank = try CodingWorkspace(id: UUID(), base: root)
        try MiniApp(id: UUID(uuidString: blank.root.lastPathComponent)!, name: "新游戏", icon: "", entry: "index.html", runtime: GameProject.runtime).save(in: blank)
        try GameProject.prepare(blank, sample: false)
        guard try blank.execute("read_file", args: ["path":"index.html"]).contains("<title>新游戏</title>"),
              try !blank.execute("read_file", args: ["path":"main.js"]).contains("createWorld") else { throw LocalFailure("新建游戏错误地使用了演示玩法") }
        var geometry = Data()
        for value: Float in [-0.5,0,0,0.5,0,0,0,1,0] {
            var bits = value.bitPattern.littleEndian
            withUnsafeBytes(of:&bits) { geometry.append(contentsOf:$0) }
        }
        for value: UInt16 in [0,1,2] {
            var bits = value.littleEndian
            withUnsafeBytes(of:&bits) { geometry.append(contentsOf:$0) }
        }
        let gltf = #"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"buffers":[{"uri":"triangle.bin","byteLength":42}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962},{"buffer":0,"byteOffset":36,"byteLength":6,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.5,0,0],"max":[0.5,1,0]},{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}]}"#
        _ = try project.execute("write_file",args:["path":"assets/triangle.gltf","content":gltf])
        _ = try project.execute("write_asset",args:["path":"assets/triangle.bin","base64":geometry.base64EncodedString()])
        try project.changeStorage("set",key:"star_best",value:"3")
        let before = try project.storedValues()
        let probe = try await GameVerifier.check(project,require3D:true,script:"""
        if(localStorage.setItem('probe','1')!==undefined || !Object.keys(localStorage).includes('probe'))throw Error('Storage 语义不兼容');localStorage.removeItem('probe');
        const pkg=await fetch('./package.json').then(r=>r.json());
        const {GLTFLoader}=await import('three/addons/loaders/GLTFLoader.js');
        const model=await new GLTFLoader().loadAsync('./assets/triangle.gltf');
        if(pkg.dependencies.three!=='0.180.0' || !model.scene.children.length)throw Error('模型或本地资源加载失败');
        const game=await import('./main.js');game.reset();
        for(const star of [...game.stars])game.collect(star);
        const won=game.getScore()===8 && document.querySelector('#status').textContent.includes('全部找到');
        game.reset();
        return {passed:won && game.getScore()===0 && localStorage.getItem('star_best')==='8',score:game.getScore()};
        """)
        guard probe["webgl"] as? Bool == true, (probe["draws"] as? Int ?? 0) > 0,
              try project.storedValues() == before else { throw LocalFailure("3D 运行或数据隔离失败") }
        let game = try String(contentsOf:project.file("main.js"),encoding:.utf8)
        var calls = 0, statuses = [String]()
        _ = try await PiRuntime().run(question:"给3D星光游戏增加可配置的转速模块",workspace:project,stop:StopSignal(),status:{statuses.append($0)},onWrite:{},infer:{ prompt in
            calls += 1
            let call: [String:Any]
            switch calls {
            case 1: call = ["tool":"write_file","arguments":["path":"src/settings.js","content":"export const speed = ;"]]
            case 2:
                let source = "import {speed} from './src/settings.js';\n" + game.replacingOccurrences(of:"star.rotation.y=t*.001",with:"star.rotation.y=t*.001*speed")
                call = ["tool":"write_file","arguments":["path":"main.js","content":source]]
            case 3,5: call = ["tool":"run_game","arguments":["script":"const {speed}=await import('./src/settings.js'); return {passed:speed===1 && document.querySelector('#game')!==null,speed};"]]
            case 4:
                guard prompt.contains("\"isError\":true") else { throw LocalFailure("游戏运行错误未反馈给 Pi") }
                call = ["tool":"edit_file","arguments":["path":"src/settings.js","oldText":"speed = ;","newText":"speed = 1;"]]
            default: return #"{"answer":"已增加转速模块并通过3D运行检查"}"#
            }
            return String(decoding:try JSONSerialization.data(withJSONObject:call),as:UTF8.self)
        })
        guard calls == 6, statuses.contains("游戏运行检查通过"),
              project.projectFiles.contains("src/settings.js"), try project.storedValues() == before else { throw LocalFailure("Pi 多文件游戏修复未完成") }
        var verificationCalls = 0
        _ = try await PiRuntime().run(question:"检查3D游戏的重开与计分",workspace:project,stop:StopSignal(),status:{_ in},onWrite:{},infer:{ prompt in
            verificationCalls += 1
            switch verificationCalls {
            case 1: return #"{"tool":"run_game","arguments":{}}"#
            case 2:
                guard prompt.contains("\"isError\":true") else { throw LocalFailure("缺少玩法自检没有反馈给模型") }
                return #"{"tool":"run_game","arguments":{"script":"return {note:'渲染成功'}"}}"#
            case 3:
                guard prompt.contains("没有明确通过") else { throw LocalFailure("没有 passed:true 的自检被接受") }
                return #"{"tool":"run_game","arguments":{"script":"const game=await import('./main.js');game.reset();game.collect(game.stars[0]);const score=game.getScore();game.reset();return {passed:score===1 && game.getScore()===0,collected:score,reset:game.getScore()};"}}"#
            default: return #"{"answer":"计分与重开已通过自检"}"#
            }
        })
        guard verificationCalls == 4 else { throw LocalFailure("玩法自检发布门槛未生效") }
        let initialGoal = "创建一个3d版本的俄罗斯方块游戏"
        let interrupted = PiRuntime(), interruptedStop = StopSignal()
        var awaitingModel = false, cancelledInference = false
        let pending = Task { @MainActor in
            do {
                _ = try await interrupted.run(question:initialGoal,workspace:project,conversationRequests:[],stop:interruptedStop,status:{_ in},onWrite:{},infer:{ _ in
                    awaitingModel = true
                    do { try await Task.sleep(for:.seconds(30)) }
                    catch { cancelledInference = true; throw error }
                    return #"{"answer":"不应执行到这里"}"#
                })
                return false
            } catch { return interruptedStop.stopped }
        }
        for _ in 0..<100 {
            if awaitingModel { break }
            try await Task.sleep(for:.milliseconds(10))
        }
        let cancellationStart = Date()
        interrupted.cancel()
        guard await pending.value, Date().timeIntervalSince(cancellationStart) < 1 else { throw LocalFailure("停止未立即取消 Pi 请求") }
        for _ in 0..<100 {
            if cancelledInference { break }
            try await Task.sleep(for:.milliseconds(10))
        }
        guard cancelledInference else { throw LocalFailure("停止后模型推理任务仍未取消") }
        var resumedPrompt = ""
        do {
            _ = try await PiRuntime().run(question:"继续",workspace:project,conversationRequests:[initialGoal],stop:StopSignal(),status:{_ in},onWrite:{},infer:{ prompt in
                resumedPrompt = prompt
                throw LocalFailure("续接上下文探针结束，不调用真实模型")
            })
        } catch {}
        guard resumedPrompt.contains(initialGoal), resumedPrompt.contains("USER GOALS"), resumedPrompt.contains("继续") else {
            throw LocalFailure("停止后继续丢失了原始游戏需求")
        }
        let goodSource = try project.execute("read_file",args:["path":"main.js"])
        do {
            var count = 0
            _ = try await PiRuntime().run(question:"修改3D游戏",workspace:project,stop:StopSignal(),status:{_ in},onWrite:{},infer:{_ in
                count += 1
                if count == 1 { return #"{"tool":"write_file","arguments":{"path":"main.js","content":"not a working game"}}"# }
                throw LocalFailure("模拟模型请求中断")
            })
            throw LocalFailure("中断测试未停止")
        } catch {
            guard try project.execute("read_file",args:["path":"main.js"]) == goodSource else { throw LocalFailure("失败的游戏修改覆盖了已发布项目") }
        }
        let copy = try CodingWorkspace(id:id,base:root)
        var item = try project.app();item = MiniApp(id:id,name:item.name,icon:item.icon,entry:item.entry,runtime:item.runtime)
        try item.save(in:copy)
        for path in project.projectFiles {
            let target = try copy.file(path)
            try FileManager.default.createDirectory(at:target.deletingLastPathComponent(),withIntermediateDirectories:true)
            try FileManager.default.copyItem(at:project.file(path),to:target)
        }
        guard try copy.storedValues().isEmpty else { throw LocalFailure("复制项目携带了存档") }
        let window = UIApplication.shared.connectedScenes.compactMap{$0 as? UIWindowScene}.flatMap(\.windows).first(where:{$0.isKeyWindow})
        for writing in [true,false] {
            let host = GameHost(project:project,validation:false)
            let web = host.makeWebView()
            web.frame = CGRect(x:-1000,y:0,width:390,height:650)
            window?.rootViewController?.view.addSubview(web)
            defer { web.stopLoading();web.configuration.userContentController.removeAllScriptMessageHandlers();web.removeFromSuperview() }
            host.load(web)
            for _ in 0..<100 {
                if let error = host.errors.first { throw LocalFailure(error) }
                if host.loaded { break }
                try await Task.sleep(for:.milliseconds(50))
            }
            guard host.loaded else { throw LocalFailure("存档测试游戏未加载") }
            if writing {
                _ = try await web.callAsyncJavaScript("const game=await import('./main.js');game.reset();for(const s of [...game.stars])game.collect(s);return true",arguments:[:],in:nil,contentWorld:.page)
                for _ in 0..<100 {
                    if try project.storedValues()["star_best"] == "8" { break }
                    try await Task.sleep(for:.milliseconds(20))
                }
                guard try project.storedValues()["star_best"] == "8" else { throw LocalFailure("游戏最高分未保存") }
            } else {
                let restored = try await web.evaluateJavaScript("localStorage.getItem('star_best')") as? String
                guard restored == "8" else { throw LocalFailure("重新打开游戏未恢复最高分") }
            }
        }
    }

    func checkProviders() async {
        let report = URL.cachesDirectory.appendingPathComponent("provider-check.txt")
        let before = choice
        let oldLocal = selected
        var fixture = APIProfile(openAI:true)
        fixture.base = "https://fixture.invalid/v1"
        fixture.model = "fixture"
        let thread = Conversation(coding:false)
        let app = MiniApp(id:UUID(),name:"fixture",icon:"")
        func turn(_ text:String) async throws -> Message {
            draft = text
            send()
            while phase != nil { try await Task.sleep(for:.milliseconds(80)) }
            guard let msg = conversation.messages.last, msg.question == text, !msg.answer.isEmpty else {
                throw LocalFailure("发送失败 " + (conversation.messages.last?.note ?? error ?? ""))
            }
            return msg
        }
        func check(_ ok:Bool, _ label:String) throws { if !ok { throw LocalFailure(label) } }
        defer {
            try? deleteApp(app)
            if let i = history.firstIndex(where:{$0.id == thread.id}) { erase(IndexSet(integer:i)) }
            try? deleteProfile(fixture.id)
            if let old = inventory.models.first(where:{$0.id==oldLocal}) { select(old) }
            choose(before)
        }
        do {
            guard let small = inventory.models.first(where:{$0.id.contains("0.5b")}) else { throw LocalFailure("缺少 0.5B 测试权重") }
            open(thread)
            choose(.local(small.id))
            let first = try await turn("请只回答数字，1+1 等于几？")
            try check(first.usage != nil && first.model == modelName,"本地推理")
            try saveProfile(fixture,key:"fixture-only")
            let second = try await turn("检查上文")
            try check(second.answer == "OK" && second.model == fixture.label,"Responses")
            let restored = LocalChat()
            try check(restored.choice == .api(fixture.id) && restored.profiles.contains(where:{$0.id == fixture.id}),"恢复设置")
            try check(restored.history.first(where: { $0.id == thread.id })?.messages.last?.activity == second.activity,"恢复对话步骤")
            fixture.format = .chat
            fixture.name = "兼容测试"
            try saveProfile(fixture,key:"fixture-only")
            let third = try await turn("继续")
            try check(third.answer == "OK" && third.model == fixture.label && conversation.id == thread.id,"Chat Completions")
            draft = "取消请求"
            send()
            stop()
            while phase != nil { try await Task.sleep(for:.milliseconds(20)) }
            try check(conversation.messages.last?.activity?.outcome == .stopped,"停止状态")
            try await checkChatPhotos(fixture)
            let project = try CodingWorkspace(id:app.id)
            try app.save(in:project)
            openApp(app)
            let creation = try await turn("做一个测试页面")
            let saved = LocalChat()
            let records = CreationRecord.matching("", apps: [app], history: saved.history)
            try check(records.count == 1 && records.first?.preview == creation.question, "分离创作历史")
            for search in [app.name, "测试页面", creation.answer] {
                try check(CreationRecord.matching(search, apps: [app], history: saved.history).first?.id == app.id, "搜索创作内容")
            }
            saved.openApp(app)
            try check(saved.conversation.coding == true && saved.conversation.messages.last?.id == creation.id, "恢复创作对话")
            try check(creation.activity?.steps.contains(where: { $0.title == "读取 SDK · http, ai, navigation" }) == true, "Pi 按需读取 SDK")
            let steps = creation.activity?.steps.map(\.title) ?? []
            try check(creation.activity?.outcome == .completed && steps.contains("检查 main.js 和原生界面") &&
                      steps.contains("已保存 main.js") && steps.contains("载入 Liquid Glass 设计规范"),"创作操作记录")
            try check(first.activity?.outcome == .completed && first.activity?.duration != nil &&
                      second.activity?.steps.contains(where:{ $0.title.contains("fixture.invalid") }) == true,"对话操作记录")
            let savedTurn = try JSONDecoder().decode(Message.self,from:JSONEncoder().encode(creation))
            try check(savedTurn.activity == creation.activity,"操作记录持久化")
            try check(try project.app().suggestedIcon?.symbol == "star.fill","Pi")
            let session = AppSession()
            func wait(_ label: String, _ test: () -> Bool) async throws {
                for _ in 0..<250 {
                    if let error = session.error ?? session.notice { throw LocalFailure(label + ": " + error) }
                    if test() { return }
                    try await Task.sleep(for:.milliseconds(20))
                }
                throw LocalFailure("等待超时 " + label + " " + (session.node?.children.first?.text ?? ""))
            }
            let dashboard = """
            const v=State("demo","")
            function render(){return VStack({align:"leading",children:[
              Hero({title:"总览",value:"30",symbol:"sun.max.fill",style:"landscape"}),
              Grid([Metric({title:"结果",value:v.value})]),
              Card([Row({title:"详情",onTap:()=>{}})]),
              TextField("数值",{value:v.value,onChange:x=>v.value=x}),
              ActionBar([Button("更新",{symbol:"arrow.clockwise",onTap:()=>{}})])
            ]})}
            """
            let layout = try await NativeScript.validateGenerated(dashboard, project: project, request: "实时输入")
            try check(layout.root.children.first?.style == "landscape" &&
                      layout.root.children[2].children.first?.action != nil &&
                      layout.bar?.children.first?.symbol == "arrow.clockwise", "原生组件和实时指标")
            try await checkFormControls()
            try await checkDeviceAPIs()
            try await checkAppPolicies()
            try await checkAPISkillWorkflows()
            let illegal = "function render(){ HTTP.get('https://fixture.invalid/data'); return Text('bad') }"
            let invalid = try? await NativeScript.validate(illegal, project: project)
            try check(invalid == nil, "禁止渲染阶段请求")
            session.load(project, chat: self)
            try await wait("首页") { session.node != nil }
            guard let button = session.node?.children.last?.action else { throw LocalFailure("缺少查询按钮") }
            session.send(button)
            try await wait("HTTP 授权") { session.permission?.request.kind == .http }
            session.respond(false)
            try await wait("拒绝") { session.node?.children.first?.text == "用户拒绝了请求" }
            session.send(button)
            try await wait("再次授权") { session.permission?.request.kind == .http }
            session.respond(true)
            session.cancel()
            try await wait("取消") { session.node?.children.first?.text == "请求已取消" }
            session.send(button)
            try await wait("取消后重试") { session.permission?.request.kind == .http }
            session.respond(true)
            try await wait("AI 授权") { session.permission?.content == "Translate Apple" }
            session.respond(true)
            try await wait("异步详情") { session.depth == 2 && session.node?.text == "Apple:OK" }
            session.send(-3)
            try await wait("返回") { session.depth == 1 && session.node?.children.first?.text == "OK" }
            session.close()
            session.load(project, chat: self)
            try await wait("恢复") { session.node?.children.first?.text == "OK" }
            try check(conversation.messages.count == 1, "独立模型上下文")
            try check((try? AppRequest(kind:.http,text:"http://fixture.invalid",system:"").endpoint()) == nil, "拒绝 HTTP")
            try deleteProfile(fixture.id)
            try check(try APIKeyStore.read(fixture.id).isEmpty && choice == .unselected,"移除接口")
            try check((try? fixture.decode(Data(),status:401)) == nil,"错误处理")
            fixture.base = "http://fixture.invalid"
            try check((try? fixture.endpoint()) == nil,"拒绝明文地址")
            try "PASS app/game skills, read_skill, chat photos, permissions, auth, interaction, Timer, Storage, HTTP.post, Photo, Notification, Location, forms, charts, creation history, activity, local, switch, history, Responses, Chat Completions, keychain, Pi, render isolation, permission denial, cancel, HTTP.get, AI.chat, navigation, restore, delete, no fallback".write(to:report,atomically:true,encoding:.utf8)
        } catch { try? error.localizedDescription.write(to:report,atomically:true,encoding:.utf8) }
    }
}
#endif
