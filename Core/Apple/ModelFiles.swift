import Foundation

struct Installed: Identifiable, Sendable, Equatable {
    let urls: [URL]
    let metadata: GGUFMetadata
    let bytes: Int64
    var url: URL { urls[0] }
    var id: String { url.lastPathComponent }
    var title: String { metadata.name ?? url.deletingPathExtension().lastPathComponent }
    var isLarge: Bool { bytes > 4_000_000_000 }
}

struct Inventory: Sendable {
    var models = [Installed]()
    var problems = [String]()
    var free: Int64?
    var partialBytes: [String: Int64] = [:]
    var downloads: [String: ModelDownload.Storage] = [:]

    func remaining(_ spec: ModelSpec) -> Int64 { downloads[spec.id]?.remaining ?? spec.size }
}

enum ModelFiles {
    static var directory: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    static func inspect(_ urls: [URL]) throws -> Installed {
        let files = try urls.map { url -> (URL, GGUFMetadata) in
            guard url.pathExtension.lowercased() == "gguf",
                  try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                throw LocalFailure("请选择 GGUF 模型文件。")
            }
            return (url, try GGUFInspector.inspect(url))
        }.sorted { $0.1.splitIndex < $1.1.splitIndex }
        guard let (first, header) = files.first, header.splitIndex == 0, files.count == header.splitCount else {
            throw LocalFailure("请同时选择一个模型的全部分片。")
        }
        guard ["qwen4exp", "qwen2", "qwen3", "qwen35"].contains(header.architecture) else {
            throw LocalFailure("不支持 \(header.architecture) 架构。请选择 Qwen4-35B-A3B、Qwen2.5 Instruct、Qwen3 或 Qwen3.5 的 GGUF。")
        }
        let names = try filenames(for: first.lastPathComponent, count: header.splitCount)
        var size: Int64 = 0
        var tensors: UInt64 = 0
        for (index, pair) in files.enumerated() {
            let (url, part) = pair
            guard url.lastPathComponent == names[index], index == part.splitIndex,
                  part.splitCount == header.splitCount, part.splitTensors == header.splitTensors,
                  part.architecture.isEmpty || part.architecture == header.architecture,
                  size <= Int64.max - Int64(part.byteCount) else {
                throw LocalFailure("模型分片不匹配，请检查文件名和版本。")
            }
            tensors += part.tensorCount
            size += Int64(part.byteCount)
        }
        guard header.splitCount == 1 || header.splitTensors == tensors else {
            throw LocalFailure("模型分片的张量总数不正确。")
        }
        return Installed(urls: files.map { $0.0 }, metadata: header, bytes: size)
    }

    private static func filenames(for first: String, count: Int) throws -> [String] {
        if count == 1 { return [first] }
        let suffix = String(format: "-00001-of-%05d.gguf", count)
        guard count <= 128, first.hasSuffix(suffix) else {
            throw LocalFailure("分片文件名应以 \(suffix) 开头编号，最多支持 128 片。")
        }
        let base = String(first.dropLast(suffix.count))
        return (1...count).map { base + String(format: "-%05d-of-%05d.gguf", $0, count) }
    }

    static func scan(catalog: [ModelSpec], in directory: URL = directory, excludeFromBackup: Bool = true) throws -> Inventory {
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        var result = Inventory()
        result.free = try? directory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
        let contents = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.fileSizeKey],
                                                  options: [.skipsHiddenFiles])
        var seen = Set<String>()
        for url in contents.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            where url.pathExtension.lowercased() == "gguf" && !seen.contains(url.lastPathComponent) {
            do {
                let part = try GGUFInspector.inspect(url)
                guard part.splitIndex == 0 else {
                    result.problems.append("\(url.lastPathComponent) 缺少首片。")
                    continue
                }
                let names = try filenames(for: url.lastPathComponent, count: part.splitCount)
                seen.formUnion(names)
                let paths = names.map { directory.appendingPathComponent($0) }
                guard paths.allSatisfy({ fm.fileExists(atPath: $0.path) }) else {
                    throw LocalFailure("分片尚未传输完整。")
                }
                let model = try inspect(paths)
                for var path in paths where excludeFromBackup {
                    var values = URLResourceValues()
                    values.isExcludedFromBackup = true
                    try? path.setResourceValues(values)
                }
                result.models.append(model)
            } catch {
                result.problems.append(url.lastPathComponent + "  " + error.localizedDescription)
            }
        }
        for spec in catalog {
            do {
                let storage = try ModelDownload.storage(spec, in: directory)
                result.downloads[spec.id] = storage
                if storage.partial > 0 { result.partialBytes[spec.id] = storage.partial }
            } catch {
                // Show cleanup even when an oversized partial prevents a resume.
                result.problems.append(error.localizedDescription)
                for file in spec.files {
                    let path = directory.appendingPathComponent(file.name + ".partial")
                    if let length = try? path.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
                       length.isRegularFile == true, let size = length.fileSize, size > 0 {
                        let amount = result.partialBytes[spec.id] ?? 0
                        result.partialBytes[spec.id] = amount + min(Int64(size), Int64.max - amount)
                    }
                }
            }
        }
        return result
    }

    static func importFiles(_ urls: [URL]) throws -> String {
        let scopes = urls.filter { $0.startAccessingSecurityScopedResource() }
        defer { scopes.forEach { $0.stopAccessingSecurityScopedResource() } }
        let model = try inspect(urls)
        let fm = FileManager.default
        let dest = directory.resolvingSymlinksInPath()
        if model.urls.allSatisfy({ $0.deletingLastPathComponent().resolvingSymlinksInPath().path == dest.path }) {
            return model.id
        }
        let staging = directory.appendingPathComponent(".import-" + UUID().uuidString)
        try fm.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: staging) }
        var committed = [URL]()
        do {
            for source in model.urls {
                let name = source.lastPathComponent
                guard !fm.fileExists(atPath: directory.appendingPathComponent(name).path) else {
                    throw LocalFailure("已有同名文件，未覆盖。请重新扫描或更换文件名。")
                }
                try fm.copyItem(at: source, to: staging.appendingPathComponent(name))
            }
            for source in model.urls.reversed() {
                let path = directory.appendingPathComponent(source.lastPathComponent)
                try fm.moveItem(at: staging.appendingPathComponent(source.lastPathComponent), to: path)
                committed.append(path)
            }
        } catch {
            for url in committed { try? fm.removeItem(at: url) }
            throw error
        }
        return model.id
    }
}
