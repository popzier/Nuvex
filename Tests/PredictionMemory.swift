// Compare MTP model layouts on the same code prompts as the installed App.
#if !targetEnvironment(simulator) || !DEBUG
#error("Requires an arm64 iOS simulator and DEBUG token capture")
#endif
import Foundation

private struct Result: Encodable {
    let model = "Qwen4-35B-A3B"
    let question: String
    let answer: String
    let usage: TokenUsage
    let memory: Snapshot
}

@main
struct PredictionMemory {
    static func main() async throws {
        let engine = Engine()
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        var s = Sampling(mode: .repack, context: 1024, maxReply: 256, temperature: 0, threads: 8)
        s.testSeed = 7319
        s.useMTP = true
        var samples = [Result]()
        for prompt in BenchmarkPrompts.codeQuestions {
            let result = try await engine.generate(url: url, architecture: "qwen4exp", history: [],
                                                   question: prompt, sampling: s, stop: StopSignal()) { _ in }
            guard result.usage.mtpProposed != nil else { throw LocalFailure("未启用 MTP。") }
            samples.append(Result(question: prompt, answer: result.text, usage: result.usage,
                                  memory: try Snapshot.read()))
        }
        await engine.unload()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        FileHandle.standardOutput.write(try encoder.encode(samples))
    }
}
