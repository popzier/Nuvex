import Foundation
import CryptoKit

struct SharedModel: Codable, Identifiable, Equatable, Sendable {
    let id: String
    let name: String
    let bytes: Int64
    var provider: String?
    var codex: CodexCatalog?
    var relayDetail: String? { provider.map { "经 Mac 转发至 " + $0 } }
}

struct MacAddress: Codable, Equatable, Sendable {
    let host: String
    let port: UInt16
    let pin: String

    static func isLAN(_ host: String) -> Bool {
        let a = host.split(separator: ".", omittingEmptySubsequences: false).compactMap { UInt8($0) }
        guard a.count == 4, a.map({ String($0) }).joined(separator: ".") == host else { return false }
        return a[0] == 10 || (a[0] == 172 && (16...31).contains(a[1])) || (a[0] == 192 && a[1] == 168)
    }

    static func fingerprint(_ der: Data) -> String {
        Data(SHA256.hash(data: der)).base64EncodedString()
    }
}

struct MacTicket: Codable {
    let address: MacAddress
    let code: String
    let version: Int

    static func parse(_ value: String) throws -> MacTicket {
        guard value.utf8.count < 1024, let ticket = try? JSONDecoder().decode(Self.self, from: Data(value.utf8)),
              ticket.version == 1, MacAddress.isLAN(ticket.address.host), ticket.address.port > 1024,
              Data(base64Encoded: ticket.address.pin)?.count == 32,
              Data(base64Encoded: ticket.code)?.count == 32 else {
            throw LocalFailure("请扫描「Nuvex Mac」里显示的局域网配对码。")
        }
        return ticket
    }
}

struct MacCall: Codable, Sendable, Equatable {
    static let maximumBodyBytes = 3 * 1024 * 1024
    var model: String?
    var prompt: String?
    var history: [[String]]?
    var stream: Bool?
    var codex: CodexSelection?
    var refreshCodex: Bool?
    var requestID: UUID?
}

struct MacReply: Codable, Sendable {
    var name: String?
    var token: String?
    var models: [SharedModel]?
    var model: String?
    var text: String?
    var error: String?
    var progress: String?
    var catalogNotice: String?
    var requestID: UUID?
    var pending: Bool?
}

struct CodexSelection: Codable, Equatable, Sendable {
    let model: String
    let effort: String
}

struct CodexOption: Codable, Equatable, Identifiable, Sendable {
    let id: String
    let name: String
    let efforts: [String]
    let defaultEffort: String
    var initial: CodexSelection { CodexSelection(model:id,effort:defaultEffort) }

    static func label(_ value: String) -> String {
        let labels = ["none":"关闭","minimal":"最低","low":"低","medium":"中","high":"高",
                      "xhigh":"超高","max":"最大","ultra":"极致"]
        return labels[value].map { $0 + " · " + value } ?? value
    }
}

struct CodexCatalog: Codable, Equatable, Sendable {
    let models: [CodexOption]
    var selection: CodexSelection

    func accepts(_ value: CodexSelection) -> Bool {
        models.contains { $0.id == value.model && $0.efforts.contains(value.effort) }
    }

    func title(_ value: CodexSelection) -> String {
        (models.first { $0.id == value.model }?.name ?? value.model) + " · " + value.effort
    }
}
