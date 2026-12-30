import Foundation
import Network
import Security
import CryptoKit

enum LAN {
    static func addresses() -> [String] {
        var head: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&head) == 0, let first = head else { return [] }
        defer { freeifaddrs(head) }
        var result = [String]()
        for item in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let info = item.pointee
            guard let addr = info.ifa_addr, addr.pointee.sa_family == AF_INET,
                  String(cString: info.ifa_name).hasPrefix("en") else { continue }
            var buf = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            if getnameinfo(addr, socklen_t(addr.pointee.sa_len), &buf, socklen_t(buf.count), nil, 0, NI_NUMERICHOST) == 0 {
                let ip = String(cString: buf)
                if MacAddress.isLAN(ip) { result.append(ip) }
            }
        }
        return result
    }

    static func secret() -> String {
        SymmetricKey(size: .bits256).withUnsafeBytes { Data($0).base64EncodedString() }
    }

    static func directory() throws -> URL {
        let dir = URL.applicationSupportDirectory.appendingPathComponent("NuvexMac", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions:0o700])
        return dir
    }

    // A local TLS identity. The phone pins its DER fingerprint from the QR code.
    static func identity() throws -> (SecIdentity, String) {
        let dir = try directory()
        let file = dir.appendingPathComponent("identity.p12")
        if !FileManager.default.fileExists(atPath: file.path) {
            let temp = dir.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: false, attributes: [.posixPermissions:0o700])
            defer { try? FileManager.default.removeItem(at: temp) }
            func openssl(_ args: [String]) throws {
                let task = Process()
                task.executableURL = URL(fileURLWithPath: "/usr/bin/openssl")
                task.currentDirectoryURL = temp
                task.arguments = args
                task.standardError = FileHandle.nullDevice
                try task.run()
                task.waitUntilExit()
                if task.terminationStatus != 0 { throw LocalFailure("无法创建本机 TLS 证书。") }
            }
            try openssl(["req","-x509","-newkey","rsa:2048","-sha256","-nodes","-keyout","key.pem","-out","cert.pem","-days","3650","-subj","/CN=NuvexMac"])
            try openssl(["pkcs12","-export","-out","identity.p12","-inkey","key.pem","-in","cert.pem","-passout","pass:qiyan-local"])
            try FileManager.default.setAttributes([.posixPermissions:0o600], ofItemAtPath:temp.appendingPathComponent("identity.p12").path)
            try FileManager.default.moveItem(at: temp.appendingPathComponent("identity.p12"), to: file)
        }
        var objects: CFArray?
        let options = [kSecImportExportPassphrase as String:"qiyan-local", kSecImportToMemoryOnly as String:true] as [String:Any]
        let status = SecPKCS12Import(try Data(contentsOf:file) as CFData, options as CFDictionary, &objects)
        guard status == errSecSuccess, let value = (objects as? [[String:Any]])?.first?[kSecImportItemIdentity as String] else {
            throw LocalFailure("无法载入本机 TLS 证书（\(status)）。")
        }
        let identity = value as! SecIdentity
        var cert: SecCertificate?
        guard SecIdentityCopyCertificate(identity, &cert) == errSecSuccess, let cert else { throw LocalFailure("证书不可用") }
        return (identity, MacAddress.fingerprint(SecCertificateCopyData(cert) as Data))
    }
}

// One HTTPS POST per connection. Only the companion client's fixed-length JSON is accepted.
final class LANRequest {
    let connection: NWConnection
    var stop: StopSignal?
    var finished: (() -> Void)?
    var route: ((String, String, MacCall) -> Void)?
    // A resumable inference belongs to the request, rather than its socket.
    var retainedRequestID: UUID?
    private(set) var completedReply: MacReply?
    private var lastProgress = "Mac 正在处理请求"
    private var partialText: String?

    func snapshot(model: String?) -> MacReply {
        if var result = completedReply {
            result.requestID = retainedRequestID
            result.pending = false
            return result
        }
        return MacReply(model: model, text: partialText, progress: lastProgress, requestID: retainedRequestID, pending: true)
    }
    private var bytes = Data()
    private var dispatched = false
    private var closed = false

    init(_ connection: NWConnection) { self.connection = connection }

    func start() {
        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .ready: self?.read()
            case .failed, .cancelled: self?.close()
            default: break
            }
        }
        connection.start(queue:.main)
        DispatchQueue.main.asyncAfter(deadline:.now()+12) { [weak self] in
            if self?.dispatched == false { self?.close() }
        }
        DispatchQueue.main.asyncAfter(deadline:.now()+310) { [weak self] in self?.close() }
    }

    func close() {
        guard !closed else { return }
        closed = true
        if retainedRequestID == nil { stop?.stop() }
        connection.cancel()
        finished?()
    }

    private func read() {
        connection.receive(minimumIncompleteLength:1, maximumLength:32768) { [weak self] data, _, done, error in
            guard let self, !self.closed else { return }
            guard error == nil, let data, !data.isEmpty else { self.close(); return }
            self.bytes.append(data)
            if self.bytes.count > MacCall.maximumBodyBytes + 8196 { self.close(); return }
            if let split = self.bytes.range(of:Data("\r\n\r\n".utf8)) {
                guard split.lowerBound <= 8192, let header = String(data:self.bytes[..<split.lowerBound],encoding:.utf8) else { self.close(); return }
                let lines = header.components(separatedBy:"\r\n")
                let first = lines[0].split(separator:" ")
                var fields = [String:String]()
                for line in lines.dropFirst() {
                    guard let colon = line.firstIndex(of:":") else { self.close(); return }
                    let key = line[..<colon].lowercased()
                    guard fields[key] == nil else { self.close(); return }
                    fields[key] = line[line.index(after:colon)...].trimmingCharacters(in:.whitespaces)
                }
                guard first.count == 3, first[0] == "POST", first[2] == "HTTP/1.1",
                      fields["transfer-encoding"] == nil,
                      let auth = fields["authorization"], auth.hasPrefix("Bearer "),
                      let length = Int(fields["content-length"] ?? ""), (2...MacCall.maximumBodyBytes).contains(length) else {
                    self.reply(MacReply(error:"请求格式错误"), 400); return
                }
                let body = self.bytes[split.upperBound...]
                if body.count >= length {
                    guard body.count == length, let call = try? JSONDecoder().decode(MacCall.self, from:body) else {
                        self.reply(MacReply(error:"无效的 JSON"), 400); return
                    }
                    self.dispatched = true
                    self.bytes = Data()
                    self.route?(String(first[1]),String(auth.dropFirst(7)),call)
                    if self.stop != nil {
                        self.connection.receive(minimumIncompleteLength:1,maximumLength:1) { [weak self] _,_,_,_ in self?.close() }
                    }
                    return
                }
            } else if self.bytes.count > 8192 { self.close(); return }
            if done { self.close() } else { self.read() }
        }
    }

    private var streaming = false
    private var sentBytes = 0

    func beginStream() {
        streaming = true
        let header = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n"
        connection.send(content:Data(header.utf8),completion:.idempotent)
    }

    func progress(_ detail: String, _ partial: String? = nil) {
        lastProgress = detail
        if let partial { partialText = partial }
        guard streaming, !closed else { return }
        var delta: String?
        if let partial {
            delta = String(decoding:partial.utf8.dropFirst(sentBytes),as:UTF8.self)
            sentBytes = partial.utf8.count
        }
        guard var line = try? JSONEncoder().encode(MacReply(text:delta,progress:detail,requestID:retainedRequestID)) else { return }
        line.append(10)
        connection.send(content:line,completion:.contentProcessed { [weak self] error in
            if error != nil { self?.close() }
        })
    }

    func reply(_ value: MacReply, _ status: Int = 200) {
        completedReply = value
        guard !closed, let body = try? JSONEncoder().encode(value) else { close(); return }
        if streaming {
            connection.send(content:body + Data([10]),completion:.contentProcessed { [weak self] _ in self?.close() })
            return
        }
        let header = "HTTP/1.1 \(status) \(status == 200 ? "OK" : "Error")\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n"
        connection.send(content:Data(header.utf8)+body,completion:.contentProcessed { [weak self] _ in self?.close() })
    }
}
