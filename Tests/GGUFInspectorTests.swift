// swiftc Core/Apple/GGUFInspector.swift Tests/GGUFInspectorTests.swift -o /tmp/gguf-tests && /tmp/gguf-tests
import Foundation

private func little<T: FixedWidthInteger>(_ value: T) -> Data {
    withUnsafeBytes(of: value.littleEndian) { Data($0) }
}

private func string(_ value: String) -> Data {
    little(UInt64(value.utf8.count)) + Data(value.utf8)
}

private func field(_ key: String, _ type: UInt32, _ value: Data) -> Data {
    string(key) + little(type) + value
}

private func fixture(version: UInt32 = 3, fields: [Data], count: UInt64 = 1,
                     row: UInt64 = 256, rows: UInt64 = 1, type: UInt32 = 19,
                     offset: UInt64 = 0, payload: Int = 50) -> Data {
    var result = Data("GGUF".utf8) + little(version) + little(count) + little(UInt64(fields.count))
    for field in fields { result.append(field) }
    if count != 0 {
        result.append(string("ffn.weight") + little(UInt32(2)) + little(row) + little(rows))
        result.append(little(type) + little(offset))
    }
    while !result.count.isMultiple(of: 32) { result.append(0) }
    result.append(Data(count: payload))
    return result
}

@main
struct GGUFInspectorTests {
    static func main() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".gguf")
        defer { try? FileManager.default.removeItem(at: url) }
        func inspect(_ data: Data) throws -> GGUFMetadata {
            try data.write(to: url)
            return try GGUFInspector.inspect(url)
        }
        func reject(_ data: Data, line: UInt = #line) throws {
            try data.write(to: url)
            do {
                _ = try GGUFInspector.inspect(url)
                fatalError("Accepted invalid file at test line \(line)")
            } catch {
                precondition(!error.localizedDescription.isEmpty)
            }
        }
        let architecture = field("general.architecture", 8, string("qwen4exp"))
        let fields = [
            field("qwen4exp.context_length", 4, little(UInt32(1_048_576))),
            field("general.name", 8, string("Qwen4-35B-A3B")),
            architecture,
            field("general.file_type", 4, little(UInt32(24)))
        ]
        for version: UInt32 in [2, 3] {
            let blob = fixture(version: version, fields: fields)
            let meta = try inspect(blob)
            precondition(meta.architecture == "qwen4exp" && meta.name == "Qwen4-35B-A3B")
            precondition(meta.quantization == "IQ1_S" && meta.contextLength == 1_048_576)
            precondition(meta.byteCount == blob.count && meta.tensorCount == 1)
            precondition(meta.splitIndex == 0 && meta.splitCount == 1 && meta.splitTensors == nil)
            for length in 0..<blob.count { try reject(blob.prefix(length)) }
        }
        // Force multiple window transitions in both a variable-width and a fixed-width array.
        var tokens = little(UInt32(8)) + little(UInt64(10_000))
        for token in 0..<10_000 { tokens.append(string("词条\(token)")) }
        let scores = little(UInt32(6)) + little(UInt64(80_000)) + Data(count: 320_000)
        let withArrays = try inspect(fixture(fields: [
            field("tokenizer.ggml.tokens", 9, tokens),
            field("tokenizer.ggml.scores", 9, scores)
        ] + fields))
        precondition(withArrays.name == "Qwen4-35B-A3B")

        let split = [
            field("split.count", 2, little(UInt16(2))),
            field("split.tensors.count", 5, little(Int32(2)))
        ]
        let first = field("split.no", 2, little(UInt16(0)))
        let second = field("split.no", 2, little(UInt16(1)))
        let part1 = try inspect(fixture(fields: fields + split + [first]))
        precondition(part1.splitCount == 2 && part1.splitIndex == 0 && part1.splitTensors == 2)
        let part2 = try inspect(fixture(fields: split + [second], row: 128, type: 41, payload: 18))
        precondition(part2.architecture.isEmpty && part2.splitIndex == 1 && part2.splitTensors == 2)

        // The Qwen4 engram shard has one IQ4_NL tensor larger than 4 GiB.
        // Model the storage with an APFS sparse file instead of allocating it.
        let header = fixture(fields: split + [second], row: 128, rows: 160_003_584, type: 20, payload: 0)
        try header.write(to: url)
        let length = UInt64(header.count) + 11_520_258_048
        let file = try FileHandle(forWritingTo: url)
        try file.truncate(atOffset: length)
        try file.close()
        let large = try GGUFInspector.inspect(url)
        precondition(large.byteCount == length && large.splitIndex == 1)

        try reject(fixture(version: 4, fields: fields))
        try reject(fixture(fields: []))
        try reject(fixture(fields: fields, count: 0))
        try reject(fixture(fields: [architecture, architecture]))
        try reject(fixture(fields: split + [first]))
        try reject(fixture(fields: fields + split))
        try reject(fixture(fields: split + [field("split.no", 2, little(UInt16(2)))]))
        try reject(fixture(fields: fields + [field("general.alignment", 4, little(UInt32(0)))]))
        try reject(fixture(fields: fields + [field("general.type", 8, string("adapter"))]))
        try reject(fixture(fields: fields + [field("tokenizer.ggml.tokens", 9, little(UInt32(8)) + little(UInt64.max))]))
        try reject(fixture(fields: fields + [field("tokenizer.ggml.scores", 9, little(UInt32(6)) + little(UInt64.max))]))
        try reject(fixture(fields: fields, row: 255))
        try reject(fixture(fields: fields, rows: UInt64.max))
        try reject(fixture(fields: fields, type: 999))
        try reject(fixture(fields: fields, offset: UInt64.max))
        print("GGUFInspectorTests passed")
    }
}
