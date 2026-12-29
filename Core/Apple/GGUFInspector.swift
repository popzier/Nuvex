import Foundation

struct GGUFMetadata: Equatable, Sendable {
    let name: String?
    let architecture: String
    let fileType: UInt32?
    let contextLength: UInt64?
    let tensorCount: UInt64
    let byteCount: UInt64
    let splitIndex: Int
    let splitCount: Int
    let splitTensors: UInt64?

    var quantization: String {
        guard let fileType else { return "未知" }
        return Self.labels[fileType] ?? "类型 \(fileType)"
    }

    // llama_ftype is a model-wide label. Individual tensors may use other formats.
    private static let labels: [UInt32: String] = [
        0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
        10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
        16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
        22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
        28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
        37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3",
        143: "PTQ1_0"
    ]
}

/// Structural preflight for little-endian GGUF v2/v3. Model compatibility and
/// weight contents still need to be checked by the inference backend.
enum GGUFInspector {
    private enum Issue: String, LocalizedError {
        case access = "无法读取模型。请确认文件已下载到本机，且允许访问。"
        case format = "文件格式不正确。请选择完整的 GGUF 模型文件。"
        case version = "仅支持小端格式的 GGUF v2 和 v3 模型。"
        case truncated = "模型文件不完整，请重新下载后再导入。"
        case invalid = "GGUF 文件的元数据或张量信息无效。"
        case split = "模型分片编号或张量总数无效，请重新下载完整分片。"
        case model = "请选择完整的语言模型，不能单独使用词表、适配器或投影文件。"
        case tensorType = "模型包含无法识别的张量格式，请更换量化版本。"

        var errorDescription: String? { rawValue }
    }

    static func inspect(_ url: URL) throws -> GGUFMetadata {
        do {
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            let reader = Reader(file: file, size: try file.seekToEnd())
            guard try reader.uint32() == 0x46554747 else { throw Issue.format }
            guard try (2...3).contains(reader.uint32()) else { throw Issue.version }
            let tensorCount = try reader.uint64()
            let keyCount = try reader.uint64()
            guard tensorCount <= 1_000_000, keyCount <= 65_536 else { throw Issue.invalid }

            var name: String?
            var architecture: String?
            var fileType: UInt32?
            var contextLengths: [String: UInt64] = [:]
            var alignment: UInt64 = 32
            var splitIndex: UInt64?
            var splitCount: UInt64 = 1
            var splitTensors: UInt64?
            var keys = Set<String>()
            var keyBytes = 0
            for _ in 0..<keyCount {
                let key = try reader.text(limit: 65535)
                keyBytes += key.utf8.count
                guard !key.isEmpty, keyBytes <= 4 * 1024 * 1024, keys.insert(key).inserted else { throw Issue.invalid }
                let type = try reader.uint32()
                switch key {
                case "general.type":
                    guard try reader.stringValue(type) == "model" else { throw Issue.model }
                case "general.architecture":
                    architecture = try reader.stringValue(type)
                case "general.name":
                    name = try reader.stringValue(type)
                case "general.file_type":
                    guard type == 4 else { throw Issue.invalid }
                    fileType = try reader.uint32()
                case "general.alignment":
                    guard type == 4 else { throw Issue.invalid }
                    alignment = UInt64(try reader.uint32())
                    guard alignment.nonzeroBitCount == 1 else { throw Issue.invalid }
                case "split.count":
                    splitCount = try reader.unsigned(type)
                case "split.no":
                    splitIndex = try reader.unsigned(type)
                case "split.tensors.count":
                    // llama.cpp writes this field as i32.
                    splitTensors = try reader.unsigned(type)
                case _ where key.hasSuffix(".context_length"):
                    contextLengths[key] = try reader.unsigned(type)
                default:
                    try reader.skipValue(type)
                }
            }
            let index = splitIndex ?? 0
            guard index < splitCount, splitCount <= UInt16.max,
                  splitCount == 1 || splitIndex != nil else { throw Issue.split }
            if let total = splitTensors {
                guard total >= tensorCount, total <= Int32.max,
                      splitCount > 1 || total == tensorCount else { throw Issue.split }
            }
            // llama.cpp permits a metadata-only first shard. Later shards
            // normally carry only the three split keys, without architecture.
            guard tensorCount > 0 || (index == 0 && splitCount > 1) else { throw Issue.model }
            let arch = architecture ?? ""
            guard index > 0 || !arch.isEmpty else { throw Issue.invalid }
            guard arch != "clip" else { throw Issue.model }
            let payload = try reader.tensorBytes(count: tensorCount, alignment: alignment)
            let start = aligned(reader.position, to: alignment)
            guard start <= reader.size, payload <= reader.size - start else { throw Issue.truncated }
            return GGUFMetadata(name: name, architecture: arch, fileType: fileType,
                                contextLength: contextLengths[arch + ".context_length"],
                                tensorCount: tensorCount, byteCount: reader.size,
                                splitIndex: Int(index), splitCount: Int(splitCount), splitTensors: splitTensors)
        } catch let issue as Issue {
            throw issue
        } catch {
            throw Issue.access
        }
    }

    // File positions are <= Int64.max, and alignment is a power of two <= 2^31.
    private static func aligned(_ value: UInt64, to alignment: UInt64) -> UInt64 {
        (value + alignment - 1) & ~(alignment - 1)
    }

    // ggml_type -> (elements, bytes) for one block. See gguf-py GGML_QUANT_SIZES.
    private static let blocks: [UInt32: (UInt64, UInt64)] = [
        0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
        8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
        13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
        18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
        23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
        29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17),
        40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1), 143: (128, 28)
    ]

    // One sliding 64 KiB window. String arrays are traversed by length, numeric
    // arrays are skipped in a single step, and no tensor payload is decoded.
    private final class Reader {
        let file: FileHandle
        let size: UInt64
        var position: UInt64 = 0
        private var base: UInt64 = 0
        private var buffer = Data()

        init(file: FileHandle, size: UInt64) {
            self.file = file
            self.size = size
        }

        func skip(_ bytes: UInt64) throws {
            guard bytes <= size - position else { throw Issue.truncated }
            position += bytes
        }

        private func take(_ count: Int) throws -> Int {
            guard UInt64(count) <= size - position else { throw Issue.truncated }
            if position - base + UInt64(count) > UInt64(buffer.count) {
                base = position
                try file.seek(toOffset: base)
                buffer = try file.read(upToCount: 65536) ?? Data()
                guard count <= buffer.count else { throw Issue.truncated }
            }
            let index = Int(position - base)
            position += UInt64(count)
            return index
        }

        private func read<T: FixedWidthInteger>(_ type: T.Type) throws -> T {
            let index = try take(MemoryLayout<T>.size)
            return buffer.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: index, as: T.self).littleEndian }
        }

        func uint32() throws -> UInt32 { try read(UInt32.self) }
        func uint64() throws -> UInt64 { try read(UInt64.self) }

        func unsigned(_ type: UInt32) throws -> UInt64 {
            switch type {
            case 0: return UInt64(try read(UInt8.self))
            case 2: return UInt64(try read(UInt16.self))
            case 4: return UInt64(try uint32())
            case 5:
                let value = try read(Int32.self)
                guard value >= 0 else { throw Issue.invalid }
                return UInt64(value)
            case 10: return try uint64()
            default: throw Issue.invalid
            }
        }

        func text(limit: UInt64) throws -> String {
            let length = try uint64()
            guard length <= limit else { throw Issue.invalid }
            let start = try take(Int(length))
            let bytes = buffer[start..<(start + Int(length))]
            guard !bytes.contains(0), let result = String(bytes: bytes, encoding: .utf8) else { throw Issue.invalid }
            return result
        }

        func stringValue(_ type: UInt32) throws -> String {
            guard type == 8 else { throw Issue.invalid }
            return try text(limit: 4096)
        }

        func skipValue(_ type: UInt32) throws {
            let element = type == 9 ? try uint32() : type
            let count = type == 9 ? try uint64() : 1
            let width: UInt64
            switch element {
            case 0, 1, 7: width = 1
            case 2, 3: width = 2
            case 4, 5, 6: width = 4
            case 10, 11, 12: width = 8
            case 8:
                guard count <= 10_000_000, count <= (size - position) / 8 else { throw Issue.invalid }
                for _ in 0..<count { try skip(uint64()) }
                return
            default: throw Issue.invalid
            }
            guard count <= (size - position) / width else { throw Issue.truncated }
            try skip(count * width)
        }

        func tensorBytes(count: UInt64, alignment: UInt64) throws -> UInt64 {
            var end: UInt64 = 0
            for _ in 0..<count {
                guard try !text(limit: 63).isEmpty else { throw Issue.invalid }
                let rank = try uint32()
                guard (1...4).contains(rank) else { throw Issue.invalid }
                let row = try uint64()
                guard row > 0, row <= Int64.max else { throw Issue.invalid }
                var elements = row
                for _ in 1..<rank {
                    let dimension = try uint64()
                    guard dimension > 0, dimension <= UInt64(Int64.max) / elements else { throw Issue.invalid }
                    elements *= dimension
                }
                guard let (block, bytes) = blocks[try uint32()] else { throw Issue.tensorType }
                let offset = try uint64()
                guard row % block == 0, offset == aligned(end, to: alignment) else { throw Issue.invalid }
                let blockCount = elements / block
                guard offset <= size, blockCount <= (size - offset) / bytes else { throw Issue.truncated }
                end = offset + blockCount * bytes
            }
            return end
        }
    }
}
