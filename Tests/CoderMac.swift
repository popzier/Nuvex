import Foundation
import llama

/// The App's actual Engine, compiled for macOS. These are never phone timings.
@main
struct CoderMac {
    struct Row: Codable {
        let id: UUID
        let model: String
        let platform: String
        let question: String
        let answer: String
        let usage: TokenUsage
        let cutShort: Bool
        let thermal: Int
    }

    static func main() async {
        do {
            let args = CommandLine.arguments
            guard args.count == 4, let rounds = Int(args[3]), (1...3).contains(rounds) else {
                throw LocalFailure("用法: coder-mac 模型.gguf 输出目录 轮数(1-3)")
            }
            let url = URL(fileURLWithPath: args[1])
            let output = URL(fileURLWithPath: args[2], isDirectory: true)
            try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
            let installed = try ModelFiles.inspect([url])
            let settings = Sampling(mode: .metal, context: 2048, maxReply: 768, temperature: 0, threads: 4)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            for round in 1...rounds {
                let engine = Engine()
                var rows = [Row]()
                for (index, question) in BenchmarkPrompts.coderQuestions.enumerated() {
                    let reply = try await engine.generate(url: url, architecture: installed.metadata.architecture,
                        history: [], question: question, sampling: settings, stop: StopSignal()) { _ in }
                    rows.append(Row(id: UUID(), model: installed.title, platform: "macOS / Apple M2 Pro / Metal / 4 threads",
                        question: question, answer: reply.text, usage: reply.usage, cutShort: reply.cutShort,
                        thermal: ProcessInfo.processInfo.thermalState.rawValue))
                    try encoder.encode(rows).write(to: output.appendingPathComponent("round\(round).json"), options: .atomic)
                    print("\(installed.title) round \(round) case \(index + 1): \(reply.count) tokens, \(reply.usage.decodeRate ?? 0) tok/s, truncated=\(reply.cutShort)")
                    fflush(stdout)
                    if index == 0 && reply.text != "5" { throw LocalFailure("算术控制题失败。") }
                    if ProcessInfo.processInfo.thermalState == .critical { throw LocalFailure("系统热状态为 critical，停止测试。") }
                }
                await engine.unload()
            }
        } catch {
            fputs("本地筛选失败: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }
}
