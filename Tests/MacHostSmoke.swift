import AppKit
import CoreImage

@main struct MacHostSmoke {
    @MainActor static func main() async {
        if CommandLine.arguments.contains(InferenceWorker.argument) { await InferenceWorker.run(); return }
        let host = ModelHost(port:19469)
        defer { host.revoke(); host.finish() }
        do {
            host.revoke()
            host.relays = []
            host.privateIDs = []
            host.initialize()
            host.start()
            for _ in 0..<150 where host.scanning || host.starting { try await Task.sleep(for:.milliseconds(100)) }
            guard let qr = host.qr, let data = qr.tiffRepresentation, let image = CIImage(data:data),
                  let detector = CIDetector(ofType:CIDetectorTypeQRCode, context:nil, options:nil),
                  let code = (detector.features(in:image).first as? CIQRCodeFeature)?.messageString else {
                throw LocalFailure(host.problem ?? "QR unavailable")
            }
            if let cache = ProcessInfo.processInfo.environment["MAC_TEST_SIM_CACHE"] {
                if ProcessInfo.processInfo.environment["TEST_CODEX"] == "1" {
                    host.relays = [.codex]
                    let temporaryID = UUID()
                    try APIKeyStore.write("temporary-test",for:temporaryID)
                    defer { try? APIKeyStore.write("",for:temporaryID) }
                    guard try APIKeyStore.read(temporaryID) == "temporary-test" else { throw LocalFailure("Mac 钥匙串异常") }
                    print("PASS Mac keychain")
                }
                let folder = URL(fileURLWithPath:cache)
                let input = folder.appendingPathComponent("mac-ticket")
                let report = folder.appendingPathComponent("mac-result")
                try code.write(to:input,atomically:true,encoding:.utf8)
                defer { try? FileManager.default.removeItem(at:input) }
                for _ in 0..<800 {
                    if let result = try? String(contentsOf:report,encoding:.utf8) {
                        print(result)
                        guard result.hasPrefix("PASS") else { throw LocalFailure("simulator") }
                        return
                    }
                    try await Task.sleep(for:.milliseconds(100))
                }
                throw LocalFailure("simulator timeout")
            }
            let ticket = try MacTicket.parse(code)
            let a = ticket.address
            let invalid = MacClient(MacAddress(host:a.host,port:a.port,pin:LAN.secret()))
            if (try? await invalid.send(.pair,token:ticket.code)) != nil { throw LocalFailure("pin") }
            let client = MacClient(a)
            let result = try await client.send(.pair,token:ticket.code)
            guard let token = result.token, (try? await client.send(.pair,token:ticket.code)) == nil else { throw LocalFailure("replay") }
            let list = try await client.send(.models,token:token)
            let check = MacCall(model:CloudRoute.codex.id,prompt:"Return exactly the digit 5. No tools.",stream:true)
            guard (try? await client.send(.generate,token:token,body:check)) == nil else { throw LocalFailure("转发未开启") }
            let live = ProcessInfo.processInfo.environment["TEST_CODEX"] == "1"
            host.relays = live ? Set(CloudRoute.allCases) : [.flash,.pro]
            let cloud = try await client.send(.models,token:token)
            guard Set((cloud.models ?? []).filter({ $0.provider != nil }).map(\.id)) == Set(host.relays.map(\.id)) else { throw LocalFailure("转发列表异常") }
            for route in [CloudRoute.flash,.pro] {
                let profile = route.profile()
                let http = try profile.request(messages:[["role":"user","content":"test"]],key:"fixture")
                let fixture = Data(#"{"choices":[{"finish_reason":"stop","message":{"content":"5"}}]}"#.utf8)
                guard http.url?.absoluteString == "https://api.deepseek.com/chat/completions",
                      http.value(forHTTPHeaderField:"Authorization") == "Bearer fixture",
                      try profile.decode(fixture,status:200) == "5" else { throw LocalFailure("DeepSeek 格式异常") }
            }
            print("PASS relay controls and DeepSeek request/response fixtures")
            if ProcessInfo.processInfo.environment["TEST_CODEX"] == "1" {
                guard let catalog = cloud.models?.first(where:{ $0.id == "relay:codex" })?.codex,
                      catalog.accepts(catalog.selection) else { throw LocalFailure(cloud.catalogNotice ?? "缺少模型列表") }
                print("PASS model/list",catalog.models.count,catalog.selection.model,catalog.selection.effort)
                var custom = check
                custom.codex = CodexSelection(model:catalog.selection.model,effort:"invalid")
                guard (try? await client.send(.generate,token:token,body:custom)) == nil else { throw LocalFailure("强度校验失败") }
                let requested = ProcessInfo.processInfo.environment["TEST_CODEX_MODELS"]?.split(separator:",").map(String.init)
                for id in requested ?? [catalog.models.last!.id] {
                    guard let model = catalog.models.first(where:{ $0.id == id }) else { throw LocalFailure("未返回 " + id) }
                    custom.codex = model.initial
                    var events = [String]()
                    let response = try await client.send(.generate,token:token,body:custom) { label,_ in
                        events.append(label)
                    }
                    print("Progress", events)
                    guard events.contains("Codex 正在处理请求") else { throw LocalFailure("缺少 Codex 进度") }
                    guard response.model == check.model, response.text?.trimmingCharacters(in:.whitespacesAndNewlines) == "5" else {
                        throw LocalFailure("Codex 转发结果异常")
                    }
                    print("PASS live Codex via LAN",id,model.defaultEffort)
                }
            }
            host.relays = []
            let inventory = try ModelFiles.scan(catalog:[],in:host.folder,excludeFromBackup:false).models
            let eligible = inventory.filter { ["qwen35", "qwen4exp"].contains($0.metadata.architecture) }
            guard list.models?.map(\.id) == eligible.map(\.id), result.models == list.models else {
                throw LocalFailure("Mac 模型版本过滤异常")
            }
            let legacy = inventory.filter { ["qwen2", "qwen3"].contains($0.metadata.architecture) }
            for model in legacy {
                do {
                    _ = try await client.send(.generate,token:token,body:MacCall(model:model.id,prompt:"2+3"))
                    throw LocalFailure("旧版模型仍可调用")
                } catch let error as LocalFailure where error.localizedDescription.contains("模型不可用") {}
            }
            print("PASS excluded legacy models",legacy.count)
            let models = (list.models ?? []).filter { $0.bytes < 3000000000 }.sorted { $0.bytes < $1.bytes }
            guard models.count >= 2 else { throw LocalFailure("需要两个小模型 " + host.issues.joined()) }
            print("PASS QR, pin, pair, replay, models",host.shared.count)
            for model in models.prefix(2) {
                let request = MacCall(model:model.id,prompt:"2 + 3 = ? Reply with one number.")
                let reply = try await client.send(.generate,token:token,body:request)
                guard reply.model == model.id, reply.text?.contains("5") == true else { throw LocalFailure("unexpected answer") }
                print("PASS",model.name,host.status)
                host.privateIDs.insert(model.id)
                guard (try? await client.send(.generate,token:token,body:request)) == nil else { throw LocalFailure("hidden") }
            }
            host.privateIDs = []
            let useLarge = ProcessInfo.processInfo.environment["TEST_QWEN4"] == "1"
            let target = useLarge ? eligible.first { $0.metadata.architecture == "qwen4exp" } : eligible.first { $0.id == models[0].id }
            guard let target else { throw LocalFailure("缺少测试模型") }
            let long = MacCall(model:target.id,prompt:"Count to 1000.",stream:true)
            do {
                _ = try await client.send(.generate,token:token,body:long) { _,delta in
                    if delta != nil { host.stop() }
                }
                throw LocalFailure("未响应停止")
            } catch let error as LocalFailure where error.localizedDescription == "已停止推理" {}
            guard host.running, !host.working, host.loaded == nil else { throw LocalFailure("停止后状态异常") }
            let short = MacCall(model:target.id,prompt:"2 + 3 = ? Reply with one number.",stream:true)
            for _ in 0..<2 {
                let answer = try await client.send(.generate,token:token,body:short)
                guard answer.text?.contains("5") == true else { throw LocalFailure("恢复推理失败") }
                print("PASS stream, stop, retry",target.title,host.status)
            }
            host.revoke()
            guard (try? await client.send(.models,token:token)) == nil else { throw LocalFailure("revocation") }
            print("PASS hide, revoke")
        } catch { print("FAIL",error.localizedDescription); exit(1) }
    }
}
