import Foundation
import llama

/// Run via Scripts/smoke.sh with a local file or the first shard of a model.
@main
struct EngineSmoke {
    static func main() async {
        if ProcessInfo.processInfo.environment["LLAMA_DEBUG"] != "1" {
            llama_log_set({ level, message, _ in
                if level == GGML_LOG_LEVEL_ERROR, let message { fputs(message, stderr) }
            }, nil)
        }
        let engine: any InferenceBackend = LlamaCppBackend()
        do {
            let arguments = CommandLine.arguments
            guard (2...3).contains(arguments.count) else {
                throw LocalFailure("请传入模型文件路径，可选第二个参数为提问内容。")
            }
            let first = URL(fileURLWithPath: arguments[1])
            let model = try ModelFiles.inspect(shards(first))
            if ProcessInfo.processInfo.environment["QWEN_BENCH"] == "1" {
                try await measure(engine, model)
                await engine.unload()
                return
            }
            let question = arguments.count > 2 ? arguments[2] : "请只用一个数字回答，2 加 3 等于几？"
            let config = Sampling(context: 1024, maxReply: 64, temperature: 0, threads: 4)
            let started = ProcessInfo.processInfo.systemUptime
            print("\(model.title) · \(model.metadata.architecture) · \(model.urls.count) 个文件 · \(model.bytes) 字节")
            let result = try await engine.generate(url: model.url, architecture: model.metadata.architecture,
                                                   history: [], question: question, sampling: config,
                                                   stop: StopSignal()) { event in
                if case .reading(0, let tokens) = event {
                    print("已加载模型，输入 \(tokens) 个词元。")
                }
            }
            let total = ProcessInfo.processInfo.systemUptime - started
            guard (1...config.maxReply).contains(result.count), !result.text.isEmpty,
                  result.duration > 0, result.omittedTurns == 0 else {
                throw LocalFailure("推理未产生有效的文本结果。")
            }
            guard abs(result.duration + result.usage.setupSeconds - result.usage.totalSeconds) < 0.005 else {
                throw LocalFailure("Backend 兼容层改变了推理耗时与加载耗时的边界。")
            }
            print(result.text)
            print(String(format: "生成 %d 个词元，推理 %.2f 秒，含加载共 %.2f 秒。", result.count, result.duration, total))
            if ProcessInfo.processInfo.environment["QWEN_EXTENDED"] == "1" {
                try await checkSession(engine, model: model, question: question, result: result, config: config)
            }
            await engine.unload()
        } catch {
            await engine.unload()
            FileHandle.standardError.write(Data("验证失败：\(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }

    private static func measure(_ engine: any InferenceBackend, _ model: Installed) async throws {
        let modeName = ProcessInfo.processInfo.environment["QWEN_MODE"] ?? "cpu"
        guard let mode = ComputeMode(rawValue: modeName),
              mode != .cache || model.metadata.architecture == "qwen4exp" else {
            throw LocalFailure("请选择 cpu、metal 或适用于 Qwen4 的 cache。")
        }
        let sampling = Sampling(mode: mode, context: 1024, maxReply: 64, temperature: 0, threads: 4)
        print("macOS · \(model.title) · \(mode.title) · \(sampling.threads) 线程")
        print("问题正文 / 总输入 / 输出 / 首 token 秒 / 输入 tok/s / 输出 tok/s")
        for text in BenchmarkPrompts.questions {
            let result = try await engine.generate(url: model.url, architecture: model.metadata.architecture,
                                                   history: [], question: text, sampling: sampling,
                                                   stop: StopSignal()) { _ in }
            let u = result.usage
            let rate = u.decodeRate.map { String(format: "%.2f", $0) } ?? "—"
            print(u.user, u.input, u.output, String(format: "%.3f %.2f", u.firstTokenSeconds, u.prefillRate), rate)
            print(result.text.prefix(36).replacingOccurrences(of: "\n", with: " "))
        }
    }

    private static func checkSession(_ engine: any InferenceBackend, model: Installed, question: String,
                                     result: Completion, config: Sampling) async throws {
        let history = [Exchange(question: question, answer: result.text)]
        let followUp = "请只用一个数字回答，在这个结果上加 1 等于几？"
        func run(_ text: String, _ history: [Exchange], _ stop: StopSignal = StopSignal()) async throws -> Completion {
            try await engine.generate(url: model.url, architecture: model.metadata.architecture,
                                      history: history, question: text, sampling: config, stop: stop) { _ in }
        }
        let second = try await run(followUp, history)
        guard second.reusedTokens > 0 else { throw LocalFailure("没有复用可用的历史词元。") }
        print("第二轮复用 \(second.reusedTokens) 个词元，回答 \(second.text)")
        let stop = StopSignal()
        do {
            _ = try await engine.generate(url: model.url, architecture: model.metadata.architecture,
                                          history: [], question: "写一段关于大海的文字。",
                                          sampling: config, stop: stop) { event in
                if case .output = event { stop.stop() }
            }
            throw LocalFailure("未及时停止。")
        } catch is CancellationError { print("停止生成通过。") }
        let replay = try await run(followUp, history)
        guard replay.reusedTokens == 0, replay.text == second.text else {
            throw LocalFailure("重建上下文后的回答不同，请检查会话缓存。")
        }
        let long = String(repeating: "超长测试", count: 1000)
        let trimmed = try await run(question, [Exchange(question: long, answer: result.text)])
        guard trimmed.omittedTurns == 1 else { throw LocalFailure("旧记录裁剪失败。") }
        do {
            _ = try await run(long, [])
            throw LocalFailure("允许了过长输入。")
        } catch let error as LocalFailure where error.localizedDescription.contains("超过上下文") {}
        print("上下文重建、历史裁剪和超长输入检查通过。")
    }

    private static func shards(_ url: URL) throws -> [URL] {
        let header = try GGUFInspector.inspect(url)
        if header.splitCount == 1 { return [url] }
        let suffix = String(format: "-00001-of-%05d.gguf", header.splitCount)
        guard header.splitIndex == 0, header.splitCount <= 128, url.lastPathComponent.hasSuffix(suffix) else {
            throw LocalFailure("请指定模型的首片，并把配套分片放在同一目录。")
        }
        let base = String(url.lastPathComponent.dropLast(suffix.count))
        return (1...header.splitCount).map { index in
            let name = base + String(format: "-%05d-of-%05d.gguf", index, header.splitCount)
            return url.deletingLastPathComponent().appendingPathComponent(name)
        }
    }
}
