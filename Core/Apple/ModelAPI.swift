import Foundation
import Security

enum ModelChoice: Codable, Equatable {
    case mac(String)
    case local(String)
    case api(UUID)
    case unselected

    var isLocal: Bool {
        if case .local = self { return true }
        return false
    }
}

struct APIProfile: Identifiable, Codable {
    enum Format: String, CaseIterable, Codable {
        case responses = "Responses"
        case chat = "Chat Completions"
        var path: String { self == .responses ? "responses" : "chat/completions" }
    }
    let id: UUID
    var name: String
    var base: String
    var model: String
    var format: Format

    init(openAI: Bool) {
        id = UUID()
        name = openAI ? "OpenAI" : ""
        base = openAI ? "https://api.openai.com/v1" : ""
        model = ""
        format = openAI ? .responses : .chat
    }

    var label: String { name == model ? model : name + " · " + model }
    var host: String { URLComponents(string: base)?.host ?? "" }

    func endpoint() throws -> URL {
        guard let parts = URLComponents(string: base), parts.scheme?.lowercased() == "https",
              let host = parts.host, !host.isEmpty, parts.user == nil, parts.password == nil,
              parts.query == nil, parts.fragment == nil, let url = parts.url else {
            throw LocalFailure("请填写 HTTPS 地址，不含账号、查询参数或密钥。")
        }
        if url.path.hasSuffix("/" + format.path) { return url }
        guard !url.path.hasSuffix("/responses"), !url.path.hasSuffix("/chat/completions") else {
            throw LocalFailure("接口路径与所选协议不一致。")
        }
        return url.appendingPathComponent(format.path)
    }

    func request(messages: [[String:String]], key: String, images: [Data] = []) throws -> URLRequest {
        var request = URLRequest(url: try endpoint(), timeoutInterval: 150)
        guard !model.isEmpty else { throw LocalFailure("请输入模型 ID。") }
        guard !key.isEmpty || host.lowercased() != "api.openai.com" else { throw LocalFailure("请填写 OpenAI API Key。") }
        guard key.rangeOfCharacter(from: .whitespacesAndNewlines) == nil else { throw LocalFailure("密钥不能包含空格或换行。") }
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField:"Content-Type")
        if !key.isEmpty { request.setValue("Bearer " + key, forHTTPHeaderField:"Authorization") }
        var input: [[String:Any]] = messages
        // Only attach explicitly selected images to this turn. Never replay photos
        // from history when the user switches models or providers.
        if !images.isEmpty {
            guard let last = messages.last, last["role"] == "user", let text = last["content"] else {
                throw LocalFailure("缺少图片对应的用户消息。")
            }
            var parts: [[String:Any]] = []
            if !text.isEmpty {
                parts.append(["type": format == .responses ? "input_text" : "text", "text": text])
            }
            for jpeg in images {
                let url = "data:image/jpeg;base64," + jpeg.base64EncodedString()
                switch format {
                case .responses: parts.append(["type":"input_image", "image_url":url])
                case .chat: parts.append(["type":"image_url", "image_url":["url":url]])
                }
            }
            input[input.count - 1]["content"] = parts
        }
        var body: [String:Any] = ["model":model]
        switch format {
        case .responses: body["input"] = input; body["store"] = false
        case .chat: body["messages"] = input
        }
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        return request
    }

    func decode(_ data: Data, status: Int) throws -> String {
        switch status {
        case 200..<300: break
        case 401,403: throw LocalFailure("认证失败，请检查 API Key 和模型权限（\(status)）。")
        case 404: throw LocalFailure("找不到接口或模型，请检查地址和模型 ID。")
        case 429: throw LocalFailure("请求受限，请检查额度或稍后重试。")
        default: throw LocalFailure("模型请求失败（HTTP \(status)），请检查协议、模型和服务状态。")
        }
        guard let json = try? JSONSerialization.jsonObject(with:data) as? [String:Any] else {
            throw LocalFailure("服务未返回 JSON，请检查接口地址。")
        }
        let text: String
        switch format {
        case .responses:
            if let state = json["status"] as? String, state != "completed" {
                throw LocalFailure("模型未完成回复，请缩短需求或检查模型配置。")
            }
            let output = json["output"] as? [[String:Any]] ?? []
            text = output.filter { $0["type"] as? String == "message" }
                .flatMap { $0["content"] as? [[String:Any]] ?? [] }
                .compactMap { $0["type"] as? String == "output_text" ? $0["text"] as? String : nil }
                .joined(separator:"\n")
        case .chat:
            let choice = (json["choices"] as? [[String:Any]])?.first
            guard choice?["finish_reason"] as? String != "length" else { throw LocalFailure("回复被截断，请拆分需求。") }
            text = ((choice?["message"] as? [String:Any])?["content"] as? String) ?? ""
        }
        guard !text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else {
            throw LocalFailure("接口没有返回文本，请检查协议和模型类型。")
        }
        return text
    }

    func generate(messages: [[String:String]], key: String? = nil, images: [Data] = []) async throws -> String {
        let request = try request(messages: messages, key: key ?? APIKeyStore.read(id), images: images)
        let config = URLSessionConfiguration.ephemeral
        #if DEBUG && targetEnvironment(simulator)
        if ProcessInfo.processInfo.environment["STUDIO_CHECK_PROVIDERS"] == "1" {
            config.protocolClasses = [ProviderFixture.self]
        } else if ProcessInfo.processInfo.environment["NUVEX_BACKGROUND_CHECK"] == "1" {
            config.protocolClasses = [BackgroundProviderFixture.self]
        }
        #endif
        config.httpShouldSetCookies = false
        config.urlCredentialStorage = nil
        let session = URLSession(configuration:config, delegate:NoRedirect(), delegateQueue:nil)
        defer { session.invalidateAndCancel() }
        let (data, response) = try await session.data(for:request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        if !images.isEmpty, [400, 413, 415, 422].contains(status) {
            throw LocalFailure("接口未接受图片（HTTP \(status)），请确认模型支持视觉输入或减少图片数量。")
        }
        return try decode(data, status: status)
    }

    final class NoRedirect: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }
}

enum APIKeyStore {
    private static func query(_ id: UUID) -> [String:Any] {
        [kSecClass as String:kSecClassGenericPassword, kSecAttrService as String:"com.example.Nuvex.api",
         kSecAttrAccount as String:id.uuidString]
    }

    static func read(_ id: UUID) throws -> String {
        var attributes = query(id)
        attributes[kSecReturnData as String] = true
        var value: CFTypeRef?
        let status = SecItemCopyMatching(attributes as CFDictionary, &value)
        if status == errSecItemNotFound { return "" }
        guard status == errSecSuccess, let data = value as? Data else { throw LocalFailure("无法读取钥匙串，请解锁设备。") }
        return String(decoding:data, as:UTF8.self)
    }

    static func write(_ value: String, for id: UUID) throws {
        let attributes = query(id)
        if value.isEmpty {
            let status = SecItemDelete(attributes as CFDictionary)
            guard status == errSecSuccess || status == errSecItemNotFound else { throw LocalFailure("无法移除密钥。") }
            return
        }
        var changes: [String:Any] = [kSecValueData as String:Data(value.utf8)]
        #if os(iOS)
        changes[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        #endif
        var status = SecItemUpdate(attributes as CFDictionary,changes as CFDictionary)
        if status == errSecItemNotFound {
            status = SecItemAdd(attributes.merging(changes) { _,new in new } as CFDictionary,nil)
        }
        guard status == errSecSuccess else { throw LocalFailure("无法保存密钥，请检查设备钥匙串。") }
    }
}
