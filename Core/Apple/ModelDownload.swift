import CryptoKit
import Foundation

struct ModelSpec: Codable, Sendable, Identifiable {
    let id, title, quant: String
    let baseModel: URL
    let license, modification: String
    let files: [File]

    static func bundledCatalog(in bundle: Bundle = .main) -> [ModelSpec] {
        guard let url = bundle.url(forResource: "Weights", withExtension: "json"),
              let data = try? Data(contentsOf: url) else { return [] }
        return (try? JSONDecoder().decode([ModelSpec].self, from: data)) ?? []
    }

    var attribution: String {
        let publishers = files.map(\.publisher).reduce(into: [String]()) { list, name in
            if !list.contains(name) { list.append(name) }
        }
        return "\(baseModel.deletingLastPathComponent().lastPathComponent) · \(publishers.joined(separator: " / ")) · \(license)"
    }

    struct File: Codable, Sendable {
        let publisher, license: String

        // Open the exact repository revision, never the multi-GB download itself.
        var sourceRevision: URL? {
            let parts = url.absoluteString.components(separatedBy: "/resolve/")
            guard parts.count == 2, let revision = parts[1].split(separator: "/").first else { return nil }
            let suffix = url.host == "modelscope.cn" ? "/files?Revision=" : "/tree/"
            return URL(string: parts[0] + suffix + revision)
        }

        let name: String
        let url: URL
        let bytes: Int64
        let sha256: String

        var sourceName: String {
            let host = url.host?.lowercased() ?? ""
            switch host {
            case "modelscope.cn", "www.modelscope.cn": return "魔搭（ModelScope）"
            case "huggingface.co", "www.huggingface.co": return "Hugging Face"
            default: return host
            }
        }
    }

    var size: Int64 { files.reduce(0) { $0 + $1.bytes } }
}

private struct DownloadError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

enum ModelDownload {
    struct Storage: Equatable, Sendable {
        var remaining: Int64
        var partial: Int64 = 0
        var sources: [String] = []
    }

    /// A completed Finder transfer can coexist with a paused in-app download.
    /// Count such a shard only once towards completion, but show its leftover cache.
    static func storage(_ spec: ModelSpec, in directory: URL) throws -> Storage {
        try validate(spec)
        var result = Storage(remaining: spec.size)
        for file in spec.files {
            let complete = try length(directory.appendingPathComponent(file.name))
            let partial = try length(directory.appendingPathComponent(file.name + ".partial")) ?? 0
            guard partial >= 0, partial <= Int64.max - result.partial else { throw conflict(file) }
            result.partial += partial
            if let complete {
                guard complete == file.bytes else { throw conflict(file) }
                result.remaining -= complete
            } else {
                guard partial <= file.bytes else { throw DownloadError("临时文件过大，请清除下载进度后重试。") }
                result.remaining -= partial
                if partial < file.bytes && !result.sources.contains(file.sourceName) {
                    result.sources.append(file.sourceName)
                }
            }
        }
        return result
    }

    private static func validate(_ spec: ModelSpec) throws {
        var names = Set<String>()
        var total: Int64 = 0
        for file in spec.files {
            guard file.url.scheme?.lowercased() == "https", file.url.host != nil,
                  !file.name.contains("/"), !file.name.hasPrefix("."), file.name.hasSuffix(".gguf"),
                  names.insert(file.name.lowercased()).inserted,
                  file.bytes > 0, file.bytes <= Int64.max - total,
                  file.sha256.count == 64, file.sha256.allSatisfy(\.isHexDigit) else {
                throw DownloadError("模型下载清单不完整或地址无效。")
            }
            total += file.bytes
        }
        guard total > 0 else { throw DownloadError("未找到可下载的模型文件。") }
    }

    // Never append to a symbolic link or remove a directory supplied via Files.
    private static func length(_ url: URL) throws -> Int64? {
        do {
            let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
            guard attributes[.type] as? FileAttributeType == .typeRegular,
                  let size = attributes[.size] as? NSNumber else {
                throw DownloadError("路径被占用，请检查 \(url.lastPathComponent)。")
            }
            return size.int64Value
        } catch CocoaError.fileReadNoSuchFile {
            return nil
        }
    }

    static func discardPartial(_ spec: ModelSpec, in directory: URL) throws {
        try validate(spec)
        for file in spec.files {
            let url = directory.appendingPathComponent(file.name + ".partial")
            if try length(url) != nil { try FileManager.default.removeItem(at: url) }
        }
    }

    static func fetch(_ spec: ModelSpec, to directory: URL,
                      progress: @escaping @Sendable (Double, String) -> Void) async throws {
        do {
            try Task.checkCancellation()
            let fm = FileManager.default
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            let needed = try storage(spec, in: directory).remaining
            let space = try directory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            if let free = space.volumeAvailableCapacityForImportantUsage, free < needed {
                let missing = ByteCountFormatter.string(fromByteCount: needed - free, countStyle: .file)
                throw DownloadError("存储空间不足，请至少再腾出 \(missing)。")
            }

            let config = URLSessionConfiguration.ephemeral
            config.urlCache = nil
            config.httpShouldSetCookies = false
            let session = URLSession(configuration: config)
            defer { session.invalidateAndCancel() }
            let total = Double(spec.size)
            var completed: Int64 = 0
            var pending: [(partial: URL, final: URL)] = []
            // Keep even complete shards resumable and removable until the whole set verifies.
            for (index, file) in spec.files.reversed().enumerated() {
                try Task.checkCancellation()
                let final = directory.appendingPathComponent(file.name)
                var partial = directory.appendingPathComponent(file.name + ".partial")
                let existing = try length(final) != nil
                let label = spec.files.count > 1 ? " · \(index + 1)/\(spec.files.count)" : ""
                func report(_ fraction: Double, _ stage: String) {
                    progress((Double(completed) + fraction * Double(file.bytes)) / total, stage + label)
                }
                if !existing {
                    if try length(partial) == nil {
                        try Data().write(to: partial, options: .withoutOverwriting)
                    }
                    var values = URLResourceValues()
                    values.isExcludedFromBackup = true
                    try? partial.setResourceValues(values)
                    try await transfer(file, to: partial, using: session) { bytes in
                        report(0.97 * Double(bytes) / Double(file.bytes), "正在下载")
                    }
                }
                let url = existing ? final : partial
                let start = existing ? 0.0 : 0.97
                report(start, "校验 SHA-256")
                let verified = try verify(file, at: url) { count in
                    report(start + (1 - start) * Double(count) / Double(file.bytes), "校验 SHA-256")
                }
                guard verified else {
                    if existing { throw conflict(file) }
                    try fm.removeItem(at: partial)
                    throw DownloadError("文件校验失败，已清理损坏的分片。请重新下载。")
                }
                try Task.checkCancellation()
                if !existing { pending.append((partial, final)) }
                completed += file.bytes
            }
            // Publish the first shard last so model discovery cannot see an incomplete set.
            var moved = 0
            do {
                for entry in pending {
                    try fm.moveItem(at: entry.partial, to: entry.final)
                    moved += 1
                }
            } catch {
                for entry in pending.prefix(moved).reversed() {
                    try? fm.moveItem(at: entry.final, to: entry.partial)
                }
                throw error
            }
            progress(1, "模型已就绪")
        } catch {
            if Task.isCancelled { throw CancellationError() }
            if let failure = error as? DownloadError { throw failure }
            if let network = error as? URLError {
                throw DownloadError("下载中断，可继续下载。请检查网络连接（\(network.errorCode)）。")
            }
            if (error as? CocoaError)?.code == .fileWriteOutOfSpace {
                throw DownloadError("存储空间不足，请释放空间后继续下载。")
            }
            throw DownloadError("无法读写模型文件。\(error.localizedDescription)")
        }
    }

    private static func conflict(_ file: ModelSpec.File) -> DownloadError {
        DownloadError("已有同名文件，内容不一致，已保留原文件。请先移走 \(file.name)。")
    }

    private static func verify(_ file: ModelSpec.File, at url: URL, report: (Int64) -> Void) throws -> Bool {
        let input = try FileHandle(forReadingFrom: url)
        defer { try? input.close() }
        var hash = SHA256()
        var bytes: Int64 = 0
        var last = Date.distantPast
        while true {
            try Task.checkCancellation()
            let count = try autoreleasepool { () -> Int in
                guard let data = try input.read(upToCount: 2 * 1024 * 1024) else { return 0 }
                hash.update(data: data)
                return data.count
            }
            if count == 0 { break }
            bytes += Int64(count)
            if bytes > file.bytes { return false }
            if Date().timeIntervalSince(last) >= 0.2 { last = Date(); report(bytes) }
        }
        return bytes == file.bytes && hash.finalize().map { String(format: "%02x", $0) }.joined() == file.sha256.lowercased()
    }

    private static func transfer(_ file: ModelSpec.File, to url: URL, using session: URLSession,
                                 report: (Int64) -> Void) async throws {
        let output = try FileHandle(forWritingTo: url)
        defer { try? output.close() }
        var offset = Int64(try output.seekToEnd())
        report(offset)
        var last = Date()
        var retries = 0
        while offset < file.bytes {
            try Task.checkCancellation()
            let end = offset + min(file.bytes - offset, 16 * 1024 * 1024)
            let stream = RangeReader.stream(file: file, bytes: offset..<end, session: session)
            do {
                for try await data in stream {
                    try Task.checkCancellation()
                    guard data.count <= end - offset else { throw DownloadError("下载分段超出预期大小。") }
                    try output.write(contentsOf: data)
                    offset += Int64(data.count)
                    if Date().timeIntervalSince(last) >= 0.2 { last = Date(); report(offset) }
                }
                try Task.checkCancellation()
                guard offset == end else { throw URLError(.networkConnectionLost) }
                retries = 0
            } catch let error as URLError where retries < 3 && error.code != .cancelled {
                try await Task.sleep(nanoseconds: 1_000_000_000 << retries)
                retries += 1
            }
        }
        try output.synchronize()
    }
}

// A foreground task streams validated HTTP ranges directly to disk. A rejected
// response (including a full 200 for a resumed range) never reaches the file.
private final class RangeReader: NSObject, URLSessionDataDelegate {
    typealias Stream = AsyncThrowingStream<Data, Error>
    private let continuation: Stream.Continuation
    private let bytes: Range<Int64>
    private let size: Int64

    private init(_ continuation: Stream.Continuation, bytes: Range<Int64>, size: Int64) {
        self.continuation = continuation
        self.bytes = bytes
        self.size = size
    }

    static func stream(file: ModelSpec.File, bytes: Range<Int64>, session: URLSession) -> Stream {
        Stream { continuation in
            let reader = RangeReader(continuation, bytes: bytes, size: file.bytes)
            let task = session.dataTask(with: reader.request(for: file.url))
            task.delegate = reader
            continuation.onTermination = { _ in task.cancel() }
            task.resume()
        }
    }

    private var interval: String { "\(bytes.lowerBound)-\(bytes.upperBound - 1)" }

    private func request(for url: URL) -> URLRequest {
        var request = URLRequest(url: url)
        request.setValue("bytes=\(interval)", forHTTPHeaderField: "Range")
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        return request
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest) async -> URLRequest? {
        guard let url = request.url, url.scheme?.lowercased() == "https" else { return nil }
        return self.request(for: url)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask,
                    didReceive response: URLResponse) async -> URLSession.ResponseDisposition {
        guard let http = response as? HTTPURLResponse, response.url?.scheme?.lowercased() == "https" else {
            continuation.finish(throwing: DownloadError("模型下载需要安全的 HTTPS 连接。"))
            return .cancel
        }
        let range = http.value(forHTTPHeaderField: "Content-Range")
        let complete = http.statusCode == 200 && bytes == 0..<size && response.expectedContentLength == size
        if complete || (http.statusCode == 206 && range == "bytes \(interval)/\(size)") { return .allow }
        let status = http.statusCode
        if status == 429 || (500...599).contains(status) {
            continuation.finish(throwing: URLError(.resourceUnavailable))
        } else {
            continuation.finish(throwing: DownloadError("下载源未返回正确的文件分段（HTTP \(status)），请稍后重试。"))
        }
        return .cancel
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        continuation.yield(data)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        continuation.finish(throwing: error)
    }
}
