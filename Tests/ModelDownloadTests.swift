// swiftc Core/Apple/ModelDownload.swift Tests/ModelDownloadTests.swift -o /tmp/model-download-tests
// /tmp/model-download-tests [--network]
import Foundation
import CryptoKit

@main
struct ModelDownloadTests {
    static func main() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let fm = FileManager.default
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let data = Data(repeating: 7, count: 2500000)
        let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let url = URL(string: "https://unused.invalid/test")!
        func sample(_ names: [String], source: URL? = nil, bytes: Int64? = nil, hash: String? = nil) -> ModelSpec {
            ModelSpec(id: "test", title: "test", quant: "test", baseModel: url,
                      license: "Apache-2.0", modification: "test", files: names.map {
                          ModelSpec.File(publisher: "test", license: "Apache-2.0", name: $0,
                                         url: source ?? url, bytes: bytes ?? Int64(data.count), sha256: hash ?? digest)
                      })
        }
        func exists(_ name: String) -> Bool { fm.fileExists(atPath: dir.appendingPathComponent(name).path) }
        func fetch(_ spec: ModelSpec) async throws {
            try await ModelDownload.fetch(spec, to: dir) { ratio, _ in precondition((0...1).contains(ratio)) }
        }
        func reject(_ spec: ModelSpec) async {
            do {
                try await fetch(spec)
                fatalError("Expected failure")
            } catch {
                precondition(!error.localizedDescription.isEmpty)
            }
        }

        let catalog = try JSONDecoder().decode([ModelSpec].self, from: Data(contentsOf: URL(fileURLWithPath: "Core/Resources/Weights.json")))
        precondition(catalog.first?.size == 12632141088)
        let split = catalog.first { $0.id == "qwen4" }!
        precondition(split.attribution == "Qwen · Unsloth / QMint AI · Apache-2.0")
        for file in catalog.flatMap(\.files) {
            let pin = file.url.pathComponents.drop(while: { $0 != "resolve" }).dropFirst().first!
            let source = file.sourceRevision!
            precondition(source.host == file.url.host && source.absoluteString.contains(pin))
            precondition(!source.path.contains("/resolve/") && !source.path.hasSuffix(".gguf"))
        }
        let spec = sample(["a.gguf", "b.gguf"])
        let a = dir.appendingPathComponent("a.gguf")
        let ap = dir.appendingPathComponent("a.gguf.partial")
        let bp = dir.appendingPathComponent("b.gguf.partial")
        func checkStorage(_ remaining: Int64, _ partial: Int64) throws {
            let actual = try ModelDownload.storage(spec, in: dir)
            precondition(actual == .init(remaining: remaining, partial: partial,
                                         sources: remaining > 0 ? ["unused.invalid"] : []))
        }
        try checkStorage(5_000_000, 0)
        let mixed = ModelSpec(id: "mixed", title: "mixed", quant: "test", baseModel: url,
                              license: "Apache-2.0", modification: "test", files:
            sample(["a.gguf"], source: URL(string: "https://modelscope.cn/a")).files +
            sample(["b.gguf"], source: URL(string: "https://huggingface.co/b")).files)
        let fresh = try ModelDownload.storage(mixed, in: dir)
        precondition(fresh.sources == ["魔搭（ModelScope）", "Hugging Face"])
        try data.write(to: ap)
        let resumed = try ModelDownload.storage(mixed, in: dir)
        precondition(resumed.sources == ["Hugging Face"])
        try fm.removeItem(at: ap)

        await reject(sample(["../a.gguf"]))
        await reject(sample(["a.gguf"], source: URL(string: "http://unused.invalid")!))
        await reject(sample(["a.gguf", "A.gguf"]))
        await reject(sample(["a.gguf"], bytes: Int64.max))
        precondition(!exists("a.gguf.partial"))
        try fm.createSymbolicLink(at: ap, withDestinationURL: bp)
        await reject(sample(["a.gguf"]))
        try fm.removeItem(at: ap)
        try Data(repeating: 0, count: data.count).write(to: ap)
        try data.write(to: bp)
        try checkStorage(0, 5_000_000)
        await reject(spec)
        try checkStorage(2_500_000, 2_500_000)
        precondition(!exists("a.gguf") && !exists("a.gguf.partial") && exists("b.gguf.partial") && !exists("b.gguf"))
        try data.write(to: ap)
        try await fetch(spec)
        precondition(exists("a.gguf") && exists("b.gguf") && !exists("a.gguf.partial"))
        try await fetch(spec)
        let wrong = Data(repeating: 3, count: data.count)
        try wrong.write(to: a)
        await reject(spec)
        let saved = try Data(contentsOf: a)
        precondition(saved == wrong)
        try data.prefix(16).write(to: bp)
        try checkStorage(0, 16)
        try ModelDownload.discardPartial(spec, in: dir)
        try checkStorage(0, 0)
        precondition(!exists("b.gguf.partial") && exists("b.gguf"))

        let cancelled = Task {
            try await ModelDownload.fetch(spec, to: dir) { _, _ in }
        }
        cancelled.cancel()
        do {
            try await cancelled.value
            fatalError("Expected cancellation")
        } catch is CancellationError {}
        print("ModelDownload offline tests passed")

        if CommandLine.arguments.contains("--network") {
            // This tiny immutable text file exercises redirects and HTTP range resumption, no weights.
            let remote = URL(string: "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja")!
            let hash = "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0"
            try Data("{#- Qwen4 Jinja chat temp".utf8).write(to: dir.appendingPathComponent("resume.gguf.partial"))
            try await fetch(sample(["resume.gguf", "fresh.gguf"], source: remote, bytes: 11897, hash: hash))
            precondition(exists("resume.gguf") && exists("fresh.gguf"))
            print("ModelDownload HTTP tests passed")
        }
    }
}
