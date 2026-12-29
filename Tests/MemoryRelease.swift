// Standalone iOS Simulator CLI, built with Engine.swift and -D DEBUG.
// Simulates a memory warning after a completed reply. The timed section
// excludes generation, task_info, notification delivery and the settling wait.
#if !targetEnvironment(simulator) || !DEBUG
#error("Build this probe for iOS Simulator with -D DEBUG")
#endif
import Foundation
import Darwin

private struct Reply: Encodable {
    let mode: String
    let batchSize: UInt32
    let answer: String
    let inputTokens: Int
    let outputTokens: Int
    let tokenIDsIncludingEOG: [Int32]
    let firstTokenSeconds: Double
    let totalSeconds: Double
}

private struct Measurement: Encodable {
    let model: String
    let question: String
    let threads: Int
    let temperature: Float
    let context: Int
    let maxReply: Int
    let simulatedMemoryWarning = true
    let memoryUnit = "bytes"
    let timedOperations = ["MemoryPolicy.release", "await Engine.unload"]
    let initialReply: Reply
    let beforeRelease: Snapshot
    let releaseAndUnloadMs: Double
    let afterUnload: Snapshot
    let after100ms: Snapshot
    let actualWaitMs: Double
    let recoveryReply: Reply
    let afterRecovery: Snapshot
}

@main
struct MemoryRelease {
    private static func measure(_ url: URL) async throws -> Measurement {
        let modelID = url.lastPathComponent
        let question = BenchmarkPrompts.questions[0]
        let engine = Engine()
        // The non-nil test seed turns on ID capture, even for greedy decoding.
        let requested = Sampling(mode: .repack, context: 1024, maxReply: 64,
                                 temperature: 0, threads: 8, testSeed: 7319)
        var policy = MemoryPolicy()
        func ask(_ settings: Sampling) async throws -> Reply {
            let result = try await engine.generate(url: url, architecture: "qwen4exp", history: [],
                                                   question: question, sampling: settings,
                                                   stop: StopSignal()) { _ in }
            let usage = result.usage
            guard result.text == "5", usage.cached == 0, usage.output == 1, !result.cutShort,
                  let ids = usage.testTokenIDs, ids.count == usage.output + 1 else {
                throw LocalFailure("Expected one uncached answer token for 5 followed by EOG (\(settings.mode.rawValue))")
            }
            return Reply(mode: settings.mode.rawValue, batchSize: settings.batchSize(isQwen4: true),
                         answer: result.text, inputTokens: usage.input, outputTokens: usage.output,
                         tokenIDsIncludingEOG: ids, firstTokenSeconds: usage.firstTokenSeconds,
                         totalSeconds: usage.totalSeconds)
        }

        // Exercise the interactive policy. The regular benchmark path bypasses it.
        let initial = policy.prepare(requested, modelID: modelID)
        guard initial == requested else { throw LocalFailure("Expected CPU repack before warning") }
        let first = try await ask(initial)
        let before = try Snapshot.read()
        let start = DispatchTime.now().uptimeNanoseconds
        policy.release(memoryWarning: true)
        await engine.unload()
        let end = DispatchTime.now().uptimeNanoseconds
        let after = try Snapshot.read()
        try await Task.sleep(for: .milliseconds(100))
        let sampled = DispatchTime.now().uptimeNanoseconds
        let settled = try Snapshot.read()

        let fallback = policy.prepare(requested, modelID: modelID)
        var expected = requested
        expected.mode = .cpu
        guard fallback == expected else { throw LocalFailure("Expected CPU without repack after warning") }
        let second = try await ask(fallback)
        let recovered = try Snapshot.read()
        await engine.unload()
        guard first.inputTokens == second.inputTokens, first.tokenIDsIncludingEOG == second.tokenIDsIncludingEOG else {
            throw LocalFailure("Input count or greedy token IDs changed after recovery")
        }
        return Measurement(model: modelID, question: question, threads: requested.threads,
                           temperature: requested.temperature, context: requested.context, maxReply: requested.maxReply,
                           initialReply: first, beforeRelease: before, releaseAndUnloadMs: Double(end - start) / 1e6,
                           afterUnload: after, after100ms: settled, actualWaitMs: Double(sampled - end) / 1e6,
                           recoveryReply: second, afterRecovery: recovered)
    }

    static func main() async {
        do {
            let args = CommandLine.arguments
            guard args.count == 2, args[1].hasPrefix("/") else {
                throw LocalFailure("Usage: mem-release /absolute/path/to/main.gguf")
            }
            let measurement = try await measure(URL(fileURLWithPath: args[1]))
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            FileHandle.standardOutput.write(try encoder.encode(measurement))
        } catch {
            FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }
}
