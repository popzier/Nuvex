import Foundation
import Security

final class MacClient: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    let address: MacAddress
    init(_ address: MacAddress) { self.address = address }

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

    enum Route: String { case pair, models, generate }

    func send(_ route: Route, token: String, body: MacCall = MacCall(),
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
        guard (request.httpBody?.count ?? 0) <= 180000 else { throw LocalFailure("请求过长，请缩短对话。") }
        do {
            if body.stream == true {
                let (bytes,response) = try await session.bytes(for:request,delegate:self)
                for try await line in bytes.lines {
                    try Task.checkCancellation()
                    let reply = try JSONDecoder().decode(MacReply.self,from:Data(line.utf8))
                    guard (response as? HTTPURLResponse)?.statusCode == 200, reply.error == nil else {
                        throw LocalFailure(reply.error ?? "Mac 未接受请求。")
                    }
                    guard let progress = reply.progress else { return reply }
                    await onProgress?(progress,reply.text)
                }
                throw LocalFailure("Mac 连接已中断，请重试。")
            }
            let (data,response) = try await session.data(for:request)
            let reply = try JSONDecoder().decode(MacReply.self,from:data)
            guard (response as? HTTPURLResponse)?.statusCode == 200, reply.error == nil else {
                throw LocalFailure(reply.error ?? "Mac 未接受请求。")
            }
            return reply
        } catch let error as URLError {
            try Task.checkCancellation()
            throw LocalFailure("无法连接 Mac（\(error.errorCode)）。请确认局域网权限、网络和共享状态，地址改变后需重新扫码。")
        }
    }
}
