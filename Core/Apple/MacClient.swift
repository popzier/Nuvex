import Foundation
import Security

@MainActor private final class MacStreamCursor {
    var started = false
    private var received = 0
    func append(_ delta: String?) { started = true; received += delta?.utf8.count ?? 0 }
    func delta(_ full: String?) -> String? {
        guard let full else { return nil }
        let bytes = full.utf8.count
        guard bytes >= received else { return nil }
        let delta = String(decoding: full.utf8.dropFirst(received), as: UTF8.self)
        received = bytes
        return delta.isEmpty ? nil : delta
    }
}

final class MacClient: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    let address: MacAddress
    private let canResume: @MainActor @Sendable () -> Bool
    init(_ address: MacAddress, canResume: @escaping @MainActor @Sendable () -> Bool = { true }) {
        self.address = address
        self.canResume = canResume
    }

    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        let space = challenge.protectionSpace
        guard space.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              space.host == address.host, let trust = space.serverTrust,
              let leaf = (SecTrustCopyCertificateChain(trust) as? [SecCertificate])?.first,
              MacAddress.fingerprint(SecCertificateCopyData(leaf) as Data) == address.pin else {
            completionHandler(.cancelAuthenticationChallenge,nil)
            return
        }
        completionHandler(.useCredential,URLCredential(trust:trust))
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        urlSession(session,didReceive:challenge,completionHandler:completionHandler)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    enum Route: String { case pair, models, generate, result, cancel }

    @MainActor func send(_ route: Route, token: String, body: MacCall = MacCall(),
              onProgress: (@MainActor @Sendable (String,String?) -> Void)? = nil) async throws -> MacReply {
        var call = body
        if route == .generate, call.requestID == nil { call.requestID = UUID() }
        let cursor = MacStreamCursor()
        defer {
            if Task.isCancelled, route == .generate, let id = call.requestID {
                let client = MacClient(address)
                Task { _ = try? await client.transmit(.cancel,token:token,body:MacCall(requestID:id)) }
            }
        }
        do {
            do {
                let reply = try await transmit(route,token:token,body:call) { detail,delta in
                    cursor.append(delta)
                    onProgress?(detail,delta)
                }
                if route != .generate || reply.pending != true { return reply }
            } catch let error as URLError {
                try Task.checkCancellation()
                guard route == .generate, error.code != .cancelled,
                      cursor.started || error.code == .networkConnectionLost || error.code == .timedOut else { throw error }
            }
            guard route == .generate, let id = call.requestID else { throw LocalFailure("Mac 返回了无效请求状态。") }
            onProgress?("等待恢复 Mac 请求",nil)
            for _ in 0..<240 {
                try Task.checkCancellation()
                while !canResume() {
                    try await Task.sleep(for:.milliseconds(250))
                }
                do {
                    let reply = try await transmit(.result,token:token,body:MacCall(requestID:id))
                    guard reply.requestID == id else { throw LocalFailure("Mac 返回的恢复请求不匹配。") }
                    if reply.pending != true { return reply }
                    onProgress?(reply.progress ?? "Mac 请求仍在运行",cursor.delta(reply.text))
                } catch let error as URLError {
                    try Task.checkCancellation()
                    guard [.notConnectedToInternet,.cannotConnectToHost,.networkConnectionLost,.timedOut,.cannotFindHost,.dnsLookupFailed].contains(error.code) else { throw error }
                    onProgress?("重新连接 Mac，保留当前进度",nil)
                } catch let error as LocalFailure where error.localizedDescription.contains("未知接口") {
                    throw LocalFailure("此 Mac 版本不支持恢复后台请求，请更新 Mac 端。")
                }
                try await Task.sleep(for:.seconds(1))
            }
            throw LocalFailure("暂时无法恢复 Mac 请求，已有对话内容已保留。")
        } catch let error as URLError {
            try Task.checkCancellation()
            throw LocalFailure("无法连接 Mac（\(error.errorCode)）。请确认局域网权限、网络和共享状态，地址改变后需重新扫码。")
        }
    }

    private func transmit(_ route: Route, token: String, body: MacCall = MacCall(),
              onProgress: (@MainActor @Sendable (String,String?) -> Void)? = nil) async throws -> MacReply {
        guard MacAddress.isLAN(address.host), Data(base64Encoded:token)?.count == 32,
              let url = URL(string:"https://\(address.host):\(address.port)/\(route.rawValue)") else {
            throw LocalFailure("配对信息无效，请重新扫码。")
        }
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        config.urlCredentialStorage = nil
        config.httpShouldSetCookies = false
        let session = URLSession(configuration:config,delegate:self,delegateQueue:nil)
        defer { session.invalidateAndCancel() }
        var request = URLRequest(url:url,timeoutInterval:route == .generate ? 300 : 12)
        request.httpMethod = "POST"
        request.setValue("Bearer " + token,forHTTPHeaderField:"Authorization")
        request.setValue("application/json",forHTTPHeaderField:"Content-Type")
        request.httpBody = try JSONEncoder().encode(body)
        guard (request.httpBody?.count ?? 0) <= MacCall.maximumBodyBytes else { throw LocalFailure("请求过长，请缩短对话。") }
        do {
            if body.stream == true {
                let (bytes,response) = try await session.bytes(for:request,delegate:self)
                for try await line in bytes.lines {
                    try Task.checkCancellation()
                    let reply = try JSONDecoder().decode(MacReply.self,from:Data(line.utf8))
                    guard (response as? HTTPURLResponse)?.statusCode == 200, reply.error == nil else {
                        throw LocalFailure(reply.error ?? "Mac 未接受请求。")
                    }
                    if reply.pending == true { return reply }
                    guard let progress = reply.progress else { return reply }
                    await onProgress?(progress,reply.text)
                }
                throw URLError(.networkConnectionLost)
            }
            let (data,response) = try await session.data(for:request)
            let reply = try JSONDecoder().decode(MacReply.self,from:data)
            guard (response as? HTTPURLResponse)?.statusCode == 200, reply.error == nil else {
                throw LocalFailure(reply.error ?? "Mac 未接受请求。")
            }
            return reply
        } catch let error as URLError {
            try Task.checkCancellation()
            throw error
        }
    }
}
