// Standalone regression for the app's Engine, using the pinned Qwen4 shards.
#if !targetEnvironment(simulator) || !DEBUG
#error("Build AppMTP for iOS Simulator with -D DEBUG")
#endif
import Foundation

@main
struct AppMTP {
    private let engine = Engine()
    private let url: URL
    private let arithmetic = BenchmarkPrompts.questions[0]
    private let lake = BenchmarkPrompts.questions[1]

    private func settings(_ enabled: Bool, _ limit: Int, _ temperature: Float = 0) -> Sampling {
        var s = Sampling(mode: .repack, context: 1024, maxReply: limit, temperature: temperature, threads: 8)
        s.useMTP = enabled
        s.testSeed = 7319 // Capture all target decisions, including EOG, even when greedy.
        return s
    }

    private func ask(_ label: String, _ question: String, _ s: Sampling,
                     history: [Exchange] = [], reuse: Bool = false) async throws -> Completion {
        let result = try await engine.generate(url: url, architecture: "qwen4exp", history: history,
                                               question: question, sampling: s, stop: StopSignal()) { _ in }
        let u = result.usage
        guard result.omittedTurns == 0, !result.text.isEmpty, u.output == result.count,
              (1...s.maxReply).contains(u.output), result.cutShort == (u.output == s.maxReply),
              let ids = u.testTokenIDs, ids.count == u.output + (result.cutShort ? 0 : 1),
              ids.allSatisfy({ $0 >= 0 }), ids.dropLast().allSatisfy({ $0 != 248046 }),
              (ids.last == 248046) == !result.cutShort else {
            throw LocalFailure("\(label) 输出长度、截断或 EOG 记录有误，ID 为 \(u.testTokenIDs ?? [])")
        }
        guard u.cached == result.reusedTokens, (0..<u.input).contains(u.cached),
              (u.cached > 0) == reuse else {
            throw LocalFailure("\(label) 历史缓存不符，复用 \(u.cached)/\(u.input) 个词元")
        }
        let active = s.useMTP && s.temperature == 0 && s.mode == .repack && s.batchLimit >= 2
        if active {
            // The target needs room for its current token and the proposed token.
            let opportunities = min(u.output, max(0, s.maxReply - 2))
            guard let proposed = u.mtpProposed, let accepted = u.mtpAccepted,
                  proposed >= 0, (0...proposed).contains(accepted) else {
                throw LocalFailure("\(label) 缺少有效的 MTP 提案或接受计数")
            }
            if let batches = u.testDraftBatches, let rolled = u.testRollbacks {
                #if QWEN_PAGING
                let graphs = batches.reduce(0, +)
                guard let p = u.testPaging, p["failures"] == 0, p["graphs"] == UInt64(graphs),
                      p["positions"] == UInt64(graphs + proposed),
                      let activeGraphs = p["active"], let mode = p["mode"],
                      p["jobs"] == activeGraphs * (mode == 5 ? 40 : 39) else {
                    throw LocalFailure("\(label) 预取未覆盖预期的主图验证阶段")
                }
                #if QWEN_LIFT
                guard mode == 0, activeGraphs == 0, p["pages"] == 0 else {
                    throw LocalFailure("\(label) 预测长度对照组不应预取")
                }
                #else
                guard (1...5).contains(mode), mode == 4 || activeGraphs == UInt64(graphs) else {
                    throw LocalFailure("\(label) 预取模式或激活次数不符")
                }
                #endif
                #endif
                let extra = batches.reduce(0, +) + accepted - u.output
                let reverted = rolled.enumerated().reduce(0) { $0 + ($1.offset + 1) * $1.element }
                guard batches.count == 4, rolled.count == 3,
                      batches.enumerated().reduce(0, { $0 + $1.offset * $1.element }) == proposed,
                      result.cutShort ? extra == -1 : (0...1).contains(extra),
                      reverted == proposed - accepted + max(0, extra) else {
                    throw LocalFailure("\(label) 多候选回滚与验证批次数不符")
                }
            } else if proposed > opportunities || !(opportunities...opportunities+1).contains(proposed + accepted) {
                throw LocalFailure("\(label) 单步 MTP 计数不符")
            }
        } else if u.mtpProposed != nil || u.mtpAccepted != nil {
            throw LocalFailure("\(label) 普通采样不应记录 MTP 计数")
        }
        let rate = u.decodeRate.map { String(format: "%.2f token/s", $0) } ?? "单词元"
        guard u.firstTokenSeconds > 0, u.totalSeconds >= u.firstTokenSeconds,
              u.output == 1 ? u.decodeRate == nil : (u.decodeRate?.isFinite == true && u.decodeSeconds > 0) else {
            throw LocalFailure("\(label) 耗时或生成速度无效")
        }
        let counters = u.mtpProposed.map { "，接受 \(u.mtpAccepted ?? 0)/\($0)" } ?? ""
        print("\(label)  输出 \(u.output)，复用 \(u.cached)\(counters)，\(rate)")
        return result
    }

    private func match(_ label: String, _ base: Completion, _ other: Completion) throws {
        guard base.usage.input == other.usage.input, base.text == other.text, base.cutShort == other.cutShort,
              base.usage.testTokenIDs == other.usage.testTokenIDs else {
            throw LocalFailure("\(label) 与基准不一致，预期 \(base.usage.testTokenIDs ?? [])，实际 \(other.usage.testTokenIDs ?? [])")
        }
    }

    private func conversation(_ enabled: Bool) async throws -> Completion {
        let label = enabled ? "MTP" : "贪心"
        let first = try await ask(label + " 首轮", arithmetic, settings(enabled, 8))
        guard first.text == "5", first.usage.testTokenIDs == [20, 248046] else {
            throw LocalFailure("\(label) 算术题应输出 5 后接 EOG")
        }
        let history = [Exchange(question: arithmetic, answer: first.text)]
        let next = try await ask(label + " 续问", "请只用一个数字回答，在这个结果上加 1 等于几？",
                                 settings(enabled, 8), history: history, reuse: true)
        // Even a matched EOG must be rolled back before reusing the conversation.
        guard next.reusedTokens == first.usage.input + first.count else {
            throw LocalFailure("\(label) 没有复用首轮问题和答案的完整前缀")
        }
        return next
    }

    private func stopDuringDecode(_ expected: Completion, question: String? = nil, limit: Int = 32) async throws {
        let stop = StopSignal()
        let invalid = StopSignal()
        do {
            _ = try await engine.generate(url: url, architecture: "qwen4exp", history: [],
                                          question: question ?? lake, sampling: settings(true, limit), stop: stop) { event in
                guard case let .output(text, count) = event, count >= expected.count else { return }
                if stop.stopped || count != expected.count || text.trimmingCharacters(in: .whitespacesAndNewlines) != expected.text { invalid.stop() }
                stop.stop()
            }
            throw LocalFailure("主动停止后仍然正常返回了完整结果")
        } catch is CancellationError {
            guard stop.stopped, !invalid.stopped else { throw LocalFailure("停止位置有误或停止后仍有输出") }
            print("MTP 在第 \(expected.count) 个词元后停止，收到取消信号")
        }
    }

    private func run() async throws {
        guard !Sampling.defaults.useMTP else { throw LocalFailure("模拟器默认设置意外开启了 MTP") }
        let baseFollow = try await conversation(false)
        let baseline = try await ask("贪心长答", lake, settings(false, 32))
        let continuation = "用一句话续写这段文字。"
        let prior = [Exchange(question: lake, answer: baseline.text)]
        let baseContinuation = try await ask("贪心续写", continuation, settings(false, 16),
                                             history: prior, reuse: true)
        let sampled = try await ask("固定种子采样", lake, settings(false, 12, 0.7))
        guard let greedyIDs = baseline.usage.testTokenIDs, let sampledIDs = sampled.usage.testTokenIDs,
              !greedyIDs.starts(with: sampledIDs) else {
            throw LocalFailure("当前种子没有区分普通采样与贪心解码，无法验证回退")
        }
        let follow = try await conversation(true)
        try match("多轮续问", baseFollow, follow)
        let speculative = try await ask("MTP 长答", lake, settings(true, 32))
        try match("长答", baseline, speculative)
        guard baseline.cutShort, let proposed = speculative.usage.mtpProposed,
              let accepted = speculative.usage.mtpAccepted, accepted > 0, accepted < proposed else {
            throw LocalFailure("长答未同时覆盖接受和拒绝提案的路径")
        }
        let next = try await ask("MTP 续写", continuation, settings(true, 16), history: prior, reuse: true)
        guard next.reusedTokens == baseContinuation.reusedTokens,
              next.reusedTokens == baseline.usage.input + baseline.count - 1 else {
            throw LocalFailure("截断回复的缓存边界与主模型实际处理的位置不符")
        }
        try match("含接受和回滚的多轮续写", baseContinuation, next)

        var prefix = speculative
        for n in 1...3 {
            prefix = try await ask("MTP 上限 \(n)", lake, settings(true, n))
            guard prefix.cutShort, prefix.usage.testTokenIDs == Array((baseline.usage.testTokenIDs ?? []).prefix(n)) else {
                throw LocalFailure("上限 \(n) 时出现漏词、越界或额外的 EOG")
            }
        }
        try await stopDuringDecode(prefix)
        // Extend exactly the interrupted prefix. Repeating the original prompt alone
        // would cause even stale state to be discarded by the prefix-length check.
        let history = [Exchange(question: lake, answer: prefix.text)]
        let recovered = try await ask("MTP 取消后重建", arithmetic, settings(true, 8), history: history)
        let fallback = try await ask("非零温度回退", lake, settings(true, 12, 0.7))
        try match("固定种子采样回退", sampled, fallback)
        let cold = try await ask("关闭 MTP 后重建", arithmetic, settings(false, 8), history: history)
        try match("取消后恢复", cold, recovered)
        let replay = try await ask("切回贪心长答", lake, settings(false, 32))
        try match("关闭 MTP", baseline, replay)
        #if QWEN_DEPTH
        let code = BenchmarkPrompts.codeQuestions[1]
        let plain = try await ask("编程贪心", code, settings(false, 128))
        let turns = [Exchange(question: code, answer: plain.text)]
        let ref = try await ask("贪心追问", arithmetic, settings(false, 12), history: turns, reuse: true)
        let multi = try await ask("动态预测", code, settings(true, 128))
        try match("动态预测", plain, multi)
        guard let b = multi.usage.testDraftBatches, let r = multi.usage.testRollbacks,
              b[3] > 0, r[1] + r[2] > 0 else {
            throw LocalFailure("未覆盖连续预测和多词元回滚")
        }
        print("验证批次 \(b)，回滚长度分布 \(r)")
        let more = try await ask("动态预测追问", arithmetic, settings(true, 12), history: turns, reuse: true)
        try match("连续预测后复用", ref, more)
        #if QWEN_DEPTH_REGRESSION
        // Repeat this generation and cancel when the first of three guesses
        // has matched. Two unconsumed rows remain in the target at that point.
        guard let index = multi.usage.firstTripleHit else { throw LocalFailure("没有三候选首行命中") }
        let partial = try await ask("中断前缀", code, settings(false, index))
        let partialTurns = [Exchange(question: code, answer: partial.text)]
        let control = try await ask("中断前缀追问", arithmetic, settings(false, 12), history: partialTurns, reuse: true)
        try await stopDuringDecode(partial, question: code, limit: 128)
        let retry = try await ask("多候选中断后重建", arithmetic, settings(true, 12), history: partialTurns)
        try match("多候选中断后重建", control, retry)
        #endif
        #endif
        var reduced = settings(true, 8)
        reduced.mode = .cpu
        reduced.batchLimit = 1
        let lowMemory = try await ask("内存降档暂停预测", arithmetic, reduced)
        guard lowMemory.text == "5" else { throw LocalFailure("降档后回答错误") }
    }

    static func main() async {
        guard CommandLine.arguments.count == 2 else {
            FileHandle.standardError.write(Data("请通过 Scripts/check-app-mtp.sh 运行。\n".utf8))
            exit(2)
        }
        let test = AppMTP(url: URL(fileURLWithPath: CommandLine.arguments[1]))
        let start = ProcessInfo.processInfo.systemUptime
        do {
            try await test.run()
            await test.engine.unload()
            print(String(format: "Engine MTP 回归通过，用时 %.2f 秒。", ProcessInfo.processInfo.systemUptime - start))
        } catch {
            await test.engine.unload()
            FileHandle.standardError.write(Data("Engine MTP 回归失败，\(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }
}
