// iOS Simulator only. Reuse the exact prompts and measurements of SimulatorMTP.
#if DFLASH && targetEnvironment(simulator)
import Foundation
import llama

private final class Capture {
    let question: String
    let input: Int
    let setup: Double
    var result: Result?

    init(_ question: String, _ input: Int, _ setup: Double) {
        self.question = question
        self.input = input
        self.setup = setup
    }

    func receive(_ r: qwen_dflash_result) {
        func values(_ ptr: UnsafePointer<Int32>, _ count: Int32) -> [Int32] {
            Array(UnsafeBufferPointer(start: ptr, count: Int(count)))
        }
        result = Result(mode: "dflash\(r.depth)", question: question, input: input,
                        tokens: values(r.tokens, r.tokenCount), draftCalls: Int(r.draftCalls),
                        targetCalls: Int(r.targetCalls),
                        proposedByDepth: values(r.proposedByDepth, r.depth).map(Int.init),
                        acceptedByDepth: values(r.acceptedByDepth, r.depth).map(Int.init),
                        rollbacks: values(r.rollbacks, r.depth).map(Int.init),
                        verifiedBatches: values(r.verifiedBatches, r.depth + 1).map(Int.init),
                        accepted: Int(r.accepted), draftSeconds: r.draftSeconds,
                        verifySeconds: r.verifySeconds, firstTokenSeconds: setup + r.firstTokenSeconds,
                        decodeSeconds: r.decodeSeconds, totalSeconds: setup + r.totalSeconds)
    }
}

func runDFlash(_ model: OpaquePointer, limit: Int, mode: String) throws -> [Result] {
    guard mode.hasPrefix("dflash"), let depth = Int32(mode.dropFirst(6)), (1...7).contains(depth),
          let path = ProcessInfo.processInfo.environment["QWEN_DRAFT_PATH"],
          let vocab = llama_model_get_vocab(model) else { throw LocalFailure("Invalid DFlash settings") }
    guard let handle = qwen_dflash_load(path) else { throw LocalFailure(String(cString: qwen_dflash_error())) }
    defer { qwen_dflash_free(handle) }
    return try simulatorQuestions().map { question in
        let start = ProcessInfo.processInfo.systemUptime
        let prompt = try ChatTemplate.make(vocab: vocab, qwen4: true, history: [], question: question,
                                           budget: 1024 - limit)
        var p = llama_context_default_params()
        p.n_ctx = 1024
        p.n_batch = 32
        p.n_ubatch = 32
        p.n_threads = 8
        p.n_threads_batch = 8
        p.n_rs_seq = UInt32(depth)
        p.n_outputs_max = UInt32(depth+1)
        p.n_outputs_max_per_seq = p.n_outputs_max
        p.offload_kqv = false
        p.op_offload = false
        var config = ggml_threadpool_params_default(p.n_threads)
        config.poll = 1
        guard let pool = ggml_threadpool_new(&config) else { throw LocalFailure("No thread pool") }
        defer { ggml_threadpool_free(pool) }
        guard let target = llama_init_from_model(model, p) else { throw LocalFailure("No target context") }
        defer { llama_free(target) }
        guard llama_n_rs_seq(target) >= UInt32(depth) else { throw LocalFailure("Missing rollback support") }
        llama_attach_threadpool(target, pool, nil)
        let capture = Capture(question, prompt.ids.count, ProcessInfo.processInfo.systemUptime - start)
        let rc = prompt.ids.withUnsafeBufferPointer { tokens in
            qwen_dflash_run_with_pool(handle, target, tokens.baseAddress, Int32(tokens.count), Int32(limit),
                            depth, p.n_threads, pool, Unmanaged.passUnretained(capture).toOpaque()) { user, row in
                guard let user, let row else { return }
                Unmanaged<Capture>.fromOpaque(user).takeUnretainedValue().receive(row.pointee)
            }
        }
        guard rc == 0, let row = capture.result, row.mode == mode else {
            throw LocalFailure(String(cString: qwen_dflash_error()))
        }
        return row
    }
}
#endif
