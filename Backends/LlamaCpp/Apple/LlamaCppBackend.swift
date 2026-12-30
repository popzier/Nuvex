import Foundation
import llama
#if os(iOS)
import os
#endif

#if QWEN_PAGING && (targetEnvironment(simulator) || QWEN_IOS_FAST)
func expertPagingStats(_ pool: OpaquePointer) -> [String: UInt64] {
    let s = qwen_paging_read(pool)
    return ["mode": s.mode, "graphs": s.graphs, "positions": s.positions, "active": s.active,
            "activeRows": s.active_rows, "jobs": s.jobs, "unique": s.unique, "proposed": s.proposed,
            "hits": s.hits, "issued": s.issued, "useful": s.useful, "pages": s.pages,
            "failures": s.failures, "ready": s.ready, "completed": s.completed,
            "drainedUS": s.drained_us, "pageins": s.pageins, "faults": s.faults]
}
#endif

enum ComputeMode: String, CaseIterable, Sendable, Codable {
    case cpu, repack, metal, cache
    var usesMetal: Bool { self == .metal || self == .cache }
    var title: String {
        switch self {
        case .cpu: "CPU"
        case .repack: "CPU + 权重重排"
        case .metal: "Metal"
        case .cache: "Metal + 专家缓存"
        }
    }
}

struct Sampling: Equatable, Sendable, Codable {
    #if QWEN_IOS_FAST
    static let maxThreads = 6
    #elseif targetEnvironment(simulator)
    static let maxThreads = 8
    #else
    static let maxThreads = 6
    #endif
    var mode = ComputeMode.cpu
    var context = InferenceParameters.defaultContextTokens
    var maxReply = 128
    var temperature: Float = 0.7
    var threads = 4
    var cacheMiB = 768
    // Request-local ceiling, never part of the saved preferences.
    var batchLimit: UInt32 = 32
    #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
    var useMTP = false
    #if QWEN_IOS_FAST
    var mtpDepth = 3
    #endif
    #endif

    func batchSize(isQwen4: Bool) -> UInt32 {
        min(batchLimit, mode == .cache && isQwen4 ? 16 : 32)
    }

    #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
    var testSeed: UInt32?
    #endif

    static var defaults: Sampling {
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        return Sampling(mode: .repack, threads: min(maxThreads, ProcessInfo.processInfo.activeProcessorCount))
        #elseif os(iOS)
        Sampling(mode: .cache)
        #else
        Sampling()
        #endif
    }
}

/// Only a warning while a model is loading, running or cached can advance
/// its limit. A burst of notifications during one unload counts once.
struct MemoryPolicy: Sendable {
    private var resident: (id: String, settings: Sampling)?
    private var reduced: (id: String, settings: Sampling)?

    mutating func prepare(_ requested: Sampling, modelID: String, benchmark: Bool = false) -> Sampling {
        var result = requested
        if !benchmark, let reduced, reduced.id == modelID {
            result.mode = reduced.settings.mode
            if result.mode == .cache { result.cacheMiB = reduced.settings.cacheMiB }
            result.batchLimit = reduced.settings.batchLimit
        }
        resident = benchmark ? nil : (modelID, result)
        return result
    }

    mutating func release(memoryWarning: Bool) {
        defer { resident = nil }
        guard memoryWarning, var current = resident else { return }
        switch current.settings.mode {
        case .cache where current.settings.cacheMiB > 768:
            current.settings.cacheMiB = 768
        case .cpu:
            current.settings.batchLimit = max(1, current.settings.batchLimit / 2)
        case .cache, .metal, .repack:
            // Cache mode already uses 16 rows. Keep that ceiling on CPU.
            if current.settings.mode == .cache { current.settings.batchLimit = 16 }
            current.settings.mode = .cpu
        }
        reduced = current
    }

    func notice(for modelID: String?) -> String? {
        guard let reduced, reduced.id == modelID else { return nil }
        if reduced.settings.mode == .cache { return "临时使用 768 MiB 专家缓存" }
        return "临时使用 CPU，每批最多 \(reduced.settings.batchLimit) 个 token"
    }
}

#if DEBUG || os(macOS)
enum BenchmarkPrompts {
    #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
    static var codeQuestions: [String] {
        [questions[0],
         "请用 Swift 写一个环形缓冲区，支持泛型、固定容量、写满时覆盖最老的元素、按顺序读出，并附两个 XCTest 用例。只输出代码。",
         "请用 Python 实现一个合并重叠时间区间的函数，支持乱序输入和空列表，端点相接时也合并。先给出代码及五个单元测试，再用中文解释时间复杂度。"]
    }
    #endif

    static var coderQuestions: [String] {
        [questions[0],
         "只输出可直接运行的 Python 3 代码，不要解释或测试。实现 merge_intervals(intervals)，输入是无序的 [start,end] 列表，start<=end。返回按 start 排序的二维列表，合并重叠或端点相接的区间，不修改输入，空列表返回空列表。使用标准库即可。",
         "只输出可直接运行的 Python 3 代码，不要解释或测试。实现 class LRUCache，构造函数 __init__(capacity) 的 capacity 为正整数。get(key) 返回对应整数值并更新最近使用顺序，未找到返回 -1。put(key,value) 新增或覆盖并更新顺序，超过容量淘汰最久未使用的键。get 和 put 均须为平均 O(1)，允许 collections.OrderedDict。",
         "只输出可直接运行的 Python 3 代码，不要解释或测试。实现 top_k_frequent(nums,k)，返回出现次数最多的至多 k 个不同整数。按次数从多到少排列，次数相同时按整数从小到大。k<=0 或空输入返回空列表，不修改输入，允许 Python 标准库。",
         "只输出可独立编译的 Swift 代码，不要解释或测试。实现 struct RingBuffer<Element>，init(capacity: Int) 接受正容量，mutating func push(_ value: Element)，mutating func pop() -> Element?，并提供 count: Int。容量固定，写满时覆盖最老的值，pop 按先进先出顺序移除，空时返回 nil。仅用 Swift 标准库或 Foundation，尽量简洁。",
         "只输出可独立编译的 Swift 代码，不要解释或测试。实现 func binarySearch(_ values: [Int], target: Int) -> Int。输入升序排列，返回 target 的第一个出现位置，没有时返回 -1。空数组也要处理，时间复杂度 O(log n)，只用 Swift 标准库。"]
    }

    static var questions: [String] {
        let text = """
        周末，小林准备和两位朋友去郊区徒步。他们计划周六早上七点在地铁站集合，乘车前往山脚，九点开始登山，下午三点原路返回。路线全长十二公里，路上没有商店，需要自带午饭和饮用水。天气预报显示中午可能下雨，山顶比市区低五度。小林已经下载了离线地图，朋友会带充电宝、急救包和备用手电。出发前他们会再次确认天气，遇到雷雨就推迟行程。
        请根据上面的计划列出出发前需要做的准备。
        """
        return ["请只用一个数字回答，2 加 3 等于几？",
                "请用中文描写清晨的湖面，写一段约两百字的散文。", text]
    }
}
#endif

#if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
// Process-wide VM events, sampled twice per benchmark answer. The counters
// include the UI and other threads, and do not measure physical disk bytes.
private func benchmarkEvents() -> task_events_info_data_t? {
    var events = task_events_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: events) / MemoryLayout<integer_t>.stride)
    let status = withUnsafeMutablePointer(to: &events) { pointer in
        pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_EVENTS_INFO), $0, &count)
        }
    }
    return status == KERN_SUCCESS ? events : nil
}
#endif

struct TokenUsage: Sendable, Codable {
    let user: Int
    let input: Int
    let cached: Int
    let output: Int
    let setupSeconds: Double
    let prefillSeconds: Double
    let firstTokenSeconds: Double
    let decodeSeconds: Double
    let totalSeconds: Double
    #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
    var mtpProposed: Int?
    var mtpAccepted: Int?
    #endif
    #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
    var testTokenIDs: [Int32]?
    var testSamplingSeconds: Double?
    var testDraftBands: Int?
    var testDraftBatches: [Int]?
    var testRollbacks: [Int]?
    var testPageins: Int?
    var testFaults: Int?
    var testPreviewUpdates: Int?
    #if QWEN_PAGING
    var testPaging: [String: UInt64]?
    #endif
    #if QWEN_DEPTH_REGRESSION
    var firstTripleHit: Int?
    #endif
    #endif

    var prefillRate: Double { Double(input - cached) / max(prefillSeconds, 0.000001) }
    var decodeRate: Double? {
        guard output > 1, decodeSeconds > 0 else { return nil }
        return Double(output - 1) / decodeSeconds
    }
}

struct Completion: Sendable, Codable {
    let usage: TokenUsage
    let text: String
    let count: Int
    let duration: Double
    let cutShort: Bool
    let omittedTurns: Int
    let reusedTokens: Int
}

// llama.cpp may call its abort function from a different native worker thread.
final class StopSignal: @unchecked Sendable {
    let cancellation: InferenceCancellation
    #if QWEN_WORKER_STOP && (targetEnvironment(simulator) || QWEN_IOS_FAST)
    // All access after publication goes through the native atomic operations.
    fileprivate let flag: UnsafeMutablePointer<UInt8>
    #endif
    init(cancellation: InferenceCancellation = InferenceCancellation()) {
        self.cancellation = cancellation
        #if QWEN_WORKER_STOP && (targetEnvironment(simulator) || QWEN_IOS_FAST)
        flag = .allocate(capacity: 1)
        flag.initialize(to: 0)
        #endif
    }
    #if QWEN_WORKER_STOP && (targetEnvironment(simulator) || QWEN_IOS_FAST)
    deinit {
        flag.deinitialize(count: 1)
        flag.deallocate()
    }
    var stopped: Bool { qwen_worker_stopped(flag) }
    func stop() { qwen_worker_stop(flag); cancellation.cancel() }
    #else
    private let lock = NSLock()
    private var value = false
    var stopped: Bool { lock.withLock { value } }
    func stop() { lock.withLock { value = true }; cancellation.cancel() }
    #endif
    func check() throws {
        if stopped || Task.isCancelled { throw CancellationError() }
    }
    func pause() { cancellation.pause() }
    func resume() { cancellation.resume() }
    func waitIfPaused() throws { try cancellation.waitIfPaused(); try check() }
}

private func shouldAbort(_ pointer: UnsafeMutableRawPointer?) -> Bool {
    guard let pointer else { return false }
    let signal = Unmanaged<StopSignal>.fromOpaque(pointer).takeUnretainedValue()
    do { try signal.waitIfPaused(); return signal.stopped }
    catch { return true }
}

private func allowLoading(_ progress: Float, _ pointer: UnsafeMutableRawPointer?) -> Bool {
    !shouldAbort(pointer)
}

#if (targetEnvironment(simulator) || QWEN_IOS_FAST)
import Accelerate

/// Per-reply policy shared with the standalone simulator benchmark.
/// Normally 13 of the last 16 first guesses must match before extending
/// with a logit gap of 3. The lift experiment also allows a first gap of
/// 5 to extend with fewer matches. Later gaps still need to reach 3.
struct DraftDepth {
    private var recent: UInt16 = 0
    var limit: Int { recent.nonzeroBitCount >= 13 ? 3 : 1 }
    mutating func record(_ hit: Bool) { recent = (recent << 1) | (hit ? 1 : 0) }

    #if QWEN_LIFT
    // The root already has logits. Let a strong margin open the second
    // row while the rolling history is still short or unreliable.
    static let allowLift = ProcessInfo.processInfo.environment["QWEN_LIFT"] != "0"
    var budget: Int { Self.allowLift ? 3 : limit }
    #else
    var budget: Int { limit }
    #endif

    static func margin(_ logits: UnsafePointer<Float>, _ best: Int32, _ size: Int32) -> Float {
        var a = -Float.infinity, b = -Float.infinity
        if best > 0 { vDSP_maxv(logits, 1, &a, vDSP_Length(best)) }
        if best + 1 < size {
            vDSP_maxv(logits.advanced(by: Int(best)+1), 1, &b, vDSP_Length(size-best-1))
        }
        return logits[Int(best)] - max(a,b)
    }

    static func extend(_ gap: Float, cautious: Bool = false) -> Bool {
        gap >= (cautious ? 5 : 3)
    }
}

/// A single Qwen4 NextN head. Only Engine uses this object, on its serial
/// executor. Destroy the draft before the target context and shared pool.
private final class PredictionHead {
    private let target: OpaquePointer
    let draft: OpaquePointer
    private let batch: OpaquePointer
    private var staged: Int32 = 0
    private var tail = [Float](repeating: 0, count: 8192)
    #if DEBUG
    var observedBands: Int?
    #endif

    init(model: OpaquePointer, target: OpaquePointer, params: llama_context_params,
         pool: OpaquePointer?) throws {
        guard llama_model_n_embd_nextn(model) == 8192, llama_model_n_layer_nextn(model) == 1,
              llama_n_rs_seq(target) >= params.n_rs_seq else {
            throw LocalFailure("当前权重缺少兼容的预测层或无法回滚，请关闭 MTP。")
        }
        self.target = target
        var p = params
        p.ctx_type = LLAMA_CONTEXT_TYPE_MTP
        p.ctx_other = target
        p.n_rs_seq = 0
        p.moe_cache_size = 0
        guard let ctx = llama_init_from_model(model, p) else {
            throw LocalFailure("无法创建 MTP 上下文，请关闭 MTP 后重试。")
        }
        guard let b = llama_batch_ext_init(ctx) else {
            llama_free(ctx)
            throw LocalFailure("无法创建 MTP 输入批次。")
        }
        draft = ctx
        batch = b
        if let pool { llama_attach_threadpool(ctx, pool, nil) }
        llama_set_embeddings_nextn(target, true, false)
        llama_set_embeddings_nextn(ctx, true, true)
    }

    deinit {
        llama_batch_ext_free(batch)
        llama_free(draft)
    }

    private func hidden(_ row: Int32) throws -> UnsafePointer<Float> {
        guard let ptr = llama_get_embeddings_nextn_ith(target, row) else {
            throw LocalFailure("未取得主模型的 MTP 隐藏状态。")
        }
        return UnsafePointer(ptr)
    }

    private func remember(_ row: Int32) throws {
        let state = try hidden(row)
        tail.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: state, count: $0.count) }
    }

    // b13721 copies each state into the batch. Borrow the target rows only
    // until the next decode, keeping just the last row for the next batch.
    private func append(_ token: llama_token, at index: Int32, state: UnsafePointer<Float>) throws {
        var position = index
        let row = llama_batch_ext_add_token(batch, 0, token)
        guard row == staged, llama_batch_ext_set_pos(batch, row, &position),
              llama_batch_ext_set_embd_state(batch, row, llama_embd(data: state, n_rows: 1, n_embd: tail.count))
        else { throw LocalFailure("MTP 词元或状态位置无效。") }
        staged += 1
    }

    func flush(_ stop: StopSignal, logits: Bool = false, bands: UInt64 = 0) throws {
        guard staged > 0 else { return }
        try stop.waitIfPaused()
        guard !logits || llama_batch_ext_set_output_logits(batch, staged - 1, true) else {
            throw LocalFailure("无法请求 MTP 输出。")
        }
        let status = logits && bands != 0
            ? qwen_sim_draft_decode(draft, batch, bands)
            : llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, batch)
        try stop.waitIfPaused()
        guard status == 0 else { throw LocalFailure("MTP 推理失败，请关闭 MTP 后重试。") }
        llama_synchronize(draft)
        llama_batch_ext_clear(batch)
        staged = 0
    }

    func prefill(_ ids: ArraySlice<llama_token>, at start: Int32, stop: StopSignal) throws {
        llama_synchronize(target)
        for (i, token) in ids.enumerated() {
            let pos = start + Int32(i)
            if i == 0 {
                try tail.withUnsafeBufferPointer { try append(token, at: pos, state: $0.baseAddress!) }
            } else {
                try append(token, at: pos, state: hidden(Int32(i - 1)))
            }
        }
        try remember(Int32(ids.count - 1))
        try flush(stop)
    }

    private func guess(vocabSize: Int32) throws -> llama_token {
        guard let scores = llama_get_logits_ith(draft, -1) else { throw LocalFailure("未取得 MTP 输出。") }
        #if DEBUG
        if vocabSize == 248320 {
            // Derive the count from the scores, so a full-head fallback is
            // visible in the recorded benchmark. -1 means mixed execution.
            var count = 0
            for i in 0..<60 where scores[i*4096].isFinite { count += 1 }
            observedBands = observedBands == nil || observedBands == count ? count : -1
        }
        #endif
        let guess = qwen_sim_greedy(scores, vocabSize)
        guard guess >= 0, guess < vocabSize else { throw LocalFailure("MTP 预测词元无效。") }
        return guess
    }

    func propose(_ token: llama_token, at pos: Int32, limit: Int, cautious: Bool, vocab: OpaquePointer,
                 vocabSize: Int32, bands: UInt64, stop: StopSignal) throws -> [llama_token] {
        try tail.withUnsafeBufferPointer { try append(token, at: pos, state: $0.baseAddress!) }
        try flush(stop, logits: limit > 0, bands: bands)
        guard limit > 0 else { return [] }
        var ids = [try guess(vocabSize: vocabSize)]
        while ids.count < limit, let last = ids.last, !llama_vocab_is_eog(vocab, last) {
            guard let scores = llama_get_logits_ith(draft, -1),
                  let state = llama_get_embeddings_nextn_ith(draft, -1) else {
                throw LocalFailure("未取得后续预测所需的状态。")
            }
            guard DraftDepth.extend(DraftDepth.margin(scores, last, vocabSize),
                                    cautious: cautious && ids.count == 1) else { break }
            try append(last, at: pos + Int32(ids.count), state: state)
            try flush(stop, logits: true, bands: bands)
            ids.append(try guess(vocabSize: vocabSize))
        }
        // These rows used draft states, even if the guesses turn out correct.
        if ids.count > 1 && !llama_memory_seq_rm(llama_get_memory(draft), 0, pos + 1, -1) {
            throw LocalFailure("预测上下文回退失败，已清除上下文。")
        }
        return ids
    }

    func verified(_ token: llama_token?, at pos: Int32, row: Int32) throws {
        // Replay the confirmed prefix with target states in the next draft.
        if let token { try append(token, at: pos, state: hidden(row)) }
        try remember(token == nil ? row : row + 1)
    }
}
#endif

/// All native operations run serially outside the UI actor. Reuse recurrent
/// state only for an exact extension of the tokens already processed.
actor LlamaCppBackend {
    #if QWEN_IOS_FAST
    private static let phoneMTP = true
    #else
    private static let phoneMTP = false
    #endif
    private static let backend: Void = {
        #if os(iOS)
        setenv("LLAMA_MOE_CACHE_WARMUP", "0", 0)
        setenv("LLAMA_MOE_CACHE_DIRECT_IO", "1", 0)
        #endif
        llama_backend_init()
    }()
    private var loadedMode: ComputeMode = .cpu
    private var model: OpaquePointer?
    private var loadedURL: URL?
    private var context: OpaquePointer?
    #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
    private var workers: OpaquePointer?
    private var workerCount: Int32 = 0
    private var prediction: PredictionHead?
    #endif
    private var contextSize = 0
    private var cacheBytes = 0
    private var contextBatch: UInt32 = 0
    private var processed: [llama_token] = []
    private var loadedMTP = false

    deinit {
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        prediction = nil
        #endif
        if let context { llama_free(context) }
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        if let workers { ggml_threadpool_free(workers) }
        #endif
        if let model { llama_model_free(model) }
    }

    private func clearContext() {
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        prediction = nil
        #endif
        if let context { llama_free(context) }
        context = nil
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        if let workers { ggml_threadpool_free(workers) }
        workers = nil
        workerCount = 0
        #endif
        processed.removeAll(keepingCapacity: false)
    }

    func unload() {
        clearContext()
        if let model { llama_model_free(model) }
        model = nil
        loadedURL = nil
    }

    private func load(_ url: URL, _ stop: StopSignal, mode: ComputeMode, moe: Bool, mtp: Bool) throws -> OpaquePointer {
        _ = Self.backend
        if loadedURL == url, loadedMode == mode, loadedMTP == mtp, let model { return model }
        unload()
        var params = llama_model_default_params()
        if mode.usesMetal && !llama_supports_gpu_offload() {
            throw LocalFailure("当前设备未启用 Metal，请切回 CPU。")
        }
        params.n_gpu_layers = mode.usesMetal ? 99 : 0
        params.load_mode = LLAMA_LOAD_MODE_MMAP
        params.lazy_mode = LLAMA_LAZY_MODE_ON
        // Only selected for the catalog's IQ1_S model. Those expert
        // matrices stay mapped while supported dense matrices are repacked.
        params.use_extra_bufts = mode == .repack && moe
        params.load_mtp = mtp
        params.progress_callback = allowLoading
        params.progress_callback_user_data = Unmanaged.passUnretained(stop).toOpaque()
        let loaded: OpaquePointer?
        // The 35B IQ1_S experts occupy about 8 GiB on Metal. Avoid crossing
        // CPU/GPU boundaries on larger Macs while keeping phone placement.
        #if os(macOS)
        let gpuExperts = mode == .metal && ProcessInfo.processInfo.physicalMemory >= 32 * 1024 * 1024 * 1024
        #else
        let gpuExperts = false
        #endif
        if moe && mode.usesMetal && !gpuExperts {
            // Same CPU expert placement as upstream -cmoe. Keep the large
            // expert matrices out of Metal's pinned buffers on unified memory.
            loaded = #"\.ffn_(up|down|gate|gate_up)_(ch|)exps"#.withCString { pattern in
                let host = llama_model_tensor_buft_override(pattern: pattern, buft: ggml_backend_cpu_buffer_type())
                return [host, llama_model_tensor_buft_override()].withUnsafeBufferPointer { overrides in
                    params.tensor_buft_overrides = overrides.baseAddress
                    return llama_model_load_from_file(url.path, params)
                }
            }
        } else {
            loaded = llama_model_load_from_file(url.path, params)
        }
        guard let handle = loaded else {
            try stop.waitIfPaused()
            throw LocalFailure("模型映射失败。请检查分片和格式，关闭占用内存的应用后重试。")
        }
        loadedURL = url
        loadedMode = mode
        loadedMTP = mtp
        model = handle
        return handle
    }

    func generate(url: URL, architecture: String, history: [Exchange], question: String,
                  sampling: Sampling, stop: StopSignal,
                  event: @Sendable (InferenceEvent) -> Void) throws -> Completion {
        let requestStart = ProcessInfo.processInfo.systemUptime
        try stop.waitIfPaused()
        event(.loading)
        defer { withExtendedLifetime(stop) {} }
        let isQwen4 = architecture == "qwen4exp"
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        let mtp = sampling.useMTP && isQwen4 && sampling.mode == .repack && sampling.temperature == 0
            && sampling.batchSize(isQwen4: true) >= 2
        #else
        let mtp = false
        #endif
        let model = try load(url, stop, mode: sampling.mode, moe: isQwen4, mtp: mtp)
        try stop.waitIfPaused()
        guard let vocab = llama_model_get_vocab(model) else { throw LocalFailure("缺少模型词表。") }
        let window = ContextWindow(requested: sampling.context, trained: Int(llama_model_n_ctx_train(model)))
        let reply = min(max(1, sampling.maxReply), max(1, window.capacity / 2))
        let prompt = try ChatTemplate.make(vocab: vocab, qwen4: isQwen4, qwen3: ["qwen3", "qwen35"].contains(architecture), history: history,
                                           question: question, budget: window.capacity - reply)
        try stop.waitIfPaused()
        let limit = window.allocation(required: prompt.ids.count + reply)
        var params = llama_context_default_params()
        params.n_ctx = UInt32(limit)
        // Cache slots for the smaller expert groups cap useful microbatch size.
        params.n_batch = sampling.batchSize(isQwen4: isQwen4)
        params.n_ubatch = params.n_batch
        params.n_outputs_max = 1
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        if mtp {
            params.n_rs_seq = 1
            #if QWEN_DEPTH
            #if QWEN_IOS_FAST
            if sampling.threads >= 4 && params.n_batch >= 4 { params.n_rs_seq = 3 }
            #else
            if sampling.threads == 8 && params.n_batch >= 4 { params.n_rs_seq = 3 }
            #endif
            #endif
            #if QWEN_IOS_FAST
            let cap = UInt32(ProcessInfo.processInfo.environment["QWEN_PHONE_MAX_DRAFT"] ?? "") ?? UInt32(min(3, max(1, sampling.mtpDepth)))
            if (1...3).contains(cap) { params.n_rs_seq = min(params.n_rs_seq, cap) }
            #endif
            params.n_outputs_max = params.n_rs_seq + 1
            params.n_outputs_max_per_seq = params.n_outputs_max
        }
        #endif
        params.n_threads = Int32(max(1, min(sampling.threads, Sampling.maxThreads)))
        params.n_threads_batch = params.n_threads
        params.offload_kqv = sampling.mode.usesMetal
        params.op_offload = sampling.mode.usesMetal && !isQwen4
        if sampling.mode == .cache && isQwen4 {
            params.moe_cache_size = min(2048, max(768, sampling.cacheMiB)) * 1024 * 1024
            params.moe_cache_cpu_share = 0
        }
        // Hybrid recurrent layers cannot be rolled back like a plain KV cache.
        // Begin again when history was trimmed, edited, or retokenized.
        if contextSize != limit || cacheBytes != params.moe_cache_size || contextBatch != params.n_batch ||
           processed.count >= prompt.ids.count || !prompt.ids.starts(with: processed) {
            clearContext()
        }
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        if workers != nil && workerCount != params.n_threads { clearContext() }
        if mtp, let context, llama_n_rs_seq(context) < params.n_rs_seq { clearContext() }
        #endif
        if context == nil {
            try ContextWindow.checkMemory(model: model, architecture: architecture, tokens: limit, mtp: mtp)
            context = llama_init_from_model(model, params)
            contextSize = limit
            cacheBytes = params.moe_cache_size
            contextBatch = params.n_batch
        }
        guard let ctx = context else {
            throw LocalFailure("无法创建推理上下文，请尝试缩短上下文或使用更小的量化模型。")
        }
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        if workers == nil && ProcessInfo.processInfo.environment["QWEN_NO_POOL"] != "1" {
            var config = ggml_threadpool_params_default(params.n_threads)
            config.poll = 1
            if let pool = ggml_threadpool_new(&config) {
                workers = pool
                workerCount = params.n_threads
                llama_attach_threadpool(ctx, pool, nil)
            }
        }
        #endif
        llama_set_n_threads(ctx, params.n_threads, params.n_threads_batch)
        func attachStop(_ context: OpaquePointer) {
            #if QWEN_WORKER_STOP && (targetEnvironment(simulator) || QWEN_IOS_FAST)
            llama_set_abort_callback(context, qwen_worker_stopped, stop.flag)
            #else
            llama_set_abort_callback(context, shouldAbort, Unmanaged.passUnretained(stop).toOpaque())
            #endif
        }
        attachStop(ctx)
        var completed = false
        defer {
            llama_set_abort_callback(ctx, nil, nil)
            #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
            if let prediction { llama_set_abort_callback(prediction.draft, nil, nil) }
            #endif
            withExtendedLifetime(stop) {}
            if !completed { clearContext() }
        }
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        if mtp && prediction == nil {
            prediction = try PredictionHead(model: model, target: ctx, params: params, pool: workers)
        }
        if let prediction {
            llama_set_n_threads(prediction.draft, params.n_threads, params.n_threads_batch)
            attachStop(prediction.draft)
        }
        #endif
        let reused = processed.count
        guard let batch = llama_batch_ext_init(ctx) else { throw LocalFailure("无法创建推理批次。") }
        defer { llama_batch_ext_free(batch) }
        guard let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params()) else {
            throw LocalFailure("无法创建采样器。")
        }
        defer { llama_sampler_free(sampler) }
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        let vocabSize = llama_vocab_n_tokens(vocab)
        let useFastSampling = isQwen4 && ProcessInfo.processInfo.environment["QWEN_ORIGINAL_SAMPLER"] != "1"
        // This reply's verified target rows guide the next proposal. Keep
        // the target itself unrestricted, including after a rejected guess.
        let useBands = prediction != nil && (params.n_threads == 8 || (Self.phoneMTP && params.n_threads == 4)) &&
            ProcessInfo.processInfo.environment["QWEN_MTP_FULL_VOCAB"] != "1"
        var history = qwen_sim_history()
        var draftBands: UInt64 = 0
        let fastSampler = useFastSampling && sampling.temperature > 0 ? qwen_sim_create(vocabSize) : nil
        defer { if let fastSampler { qwen_sim_free(fastSampler) } }
        let usePresenceStage = isQwen4 && fastSampler == nil
        #else
        let usePresenceStage = isQwen4
        #endif
        #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
        var testIDs = [Int32]()
        var testSamplingSeconds = 0.0
        #if QWEN_DEPTH_REGRESSION
        var firstTripleHit: Int?
        #endif
        prediction?.observedBands = nil
        #endif
        if sampling.temperature <= 0 {
            llama_sampler_chain_add(sampler, llama_sampler_init_greedy())
        } else {
            if usePresenceStage {
                llama_sampler_chain_add(sampler, llama_sampler_init_penalties(
                    llama_vocab_n_tokens(vocab), Int32(reply), 1.0, 0, 1.5))
            }
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(20))
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.8, 1))
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(sampling.temperature))
            #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
            let seed = sampling.testSeed ?? UInt32.random(in: 0..<UInt32.max)
            #else
            let seed = UInt32.random(in: 0..<UInt32.max)
            #endif
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed))
        }

        func sample(_ row: Int32) throws -> llama_token {
            #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
            if useFastSampling && (sampling.temperature <= 0 || fastSampler != nil) {
                let logits = llama_get_logits_ith(ctx, row)
                if useBands { draftBands = qwen_sim_track(&history, logits, vocabSize, 24) }
                let token = sampling.temperature <= 0
                    ? qwen_sim_greedy(logits, vocabSize)
                    : qwen_sim_sample(fastSampler, sampler, logits)
                guard token >= 0 else { throw LocalFailure("未能取得模型的候选词元。") }
                return token
            }
            #endif
            return llama_sampler_sample(sampler, ctx, row)
        }

        var position = Int32(reused)
        func evaluate(_ ids: ArraySlice<llama_token>, logits: Bool = true, verify: Bool = false) throws {
            try stop.waitIfPaused()
            llama_batch_ext_clear(batch)
            for id in ids {
                let idx = llama_batch_ext_add_token(batch, 0, id)
                guard idx >= 0, llama_batch_ext_set_pos(batch, idx, &position) else {
                    throw LocalFailure("无法设置模型输入位置。")
                }
                position += 1
            }
            guard !logits || llama_batch_ext_set_output_logits(batch, Int32(ids.count - 1), true) else {
                throw LocalFailure("无法请求模型输出。")
            }
            #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
            if verify {
                for row in 0..<(ids.count - 1) {
                    guard llama_batch_ext_set_output_logits(batch, Int32(row), true) else {
                        throw LocalFailure("无法请求候选验证结果。")
                    }
                }
            }
            #endif
            let result = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
            try stop.waitIfPaused()
            guard result == 0 else { throw LocalFailure("推理中断（错误码 \(result)），请缩短输入并重试。") }
            processed.append(contentsOf: ids)
        }

        let start = ProcessInfo.processInfo.systemUptime
        for index in stride(from: reused, to: prompt.ids.count, by: Int(params.n_batch)) {
            event(.reading(index, prompt.ids.count))
            let end = min(index + Int(params.n_batch), prompt.ids.count)
            try evaluate(prompt.ids[index..<end], logits: end == prompt.ids.count)
            #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
            try prediction?.prefill(prompt.ids[index..<end], at: Int32(index), stop: stop)
            #endif
        }
        llama_synchronize(ctx)
        let prefilled = ProcessInfo.processInfo.systemUptime
        var firstToken = prefilled
        var lastToken = prefilled
        #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
        var initialEvents: task_events_info_data_t?
        #endif
        var count = 0
        var bytes = [UInt8]()
        var piece = [CChar](repeating: 0, count: 256)
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        var guesses = [llama_token]()
        var verified = 0
        var depth = DraftDepth()
        let maxDraft = workers == nil ? 1 : Int(params.n_rs_seq)
        #if QWEN_DEPTH
        let pool = workers
        if maxDraft > 1, let pool { qwen_depth_enable(pool, true) }
        defer { if maxDraft > 1, let pool { qwen_depth_enable(pool, false) } }
        #endif
        #if DEBUG
        var batches = [Int](repeating: 0, count: 4)
        var rollbacks = [Int](repeating: 0, count: 3)
        #endif
        var proposed = 0, accepted = 0
        #endif
        while count < reply {
            try stop.waitIfPaused()
            #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
            let sampleStart = sampling.testSeed == nil ? 0.0 : ProcessInfo.processInfo.systemUptime
            #endif
            #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
            let remaining = guesses.count - verified
            let id = try sample(-Int32(remaining + 1))
            #else
            let id = try sample(-1)
            #endif
            #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
            if sampling.testSeed != nil {
                testSamplingSeconds += ProcessInfo.processInfo.systemUptime - sampleStart
                testIDs.append(id)
            }
            #endif
            let finished = llama_vocab_is_eog(vocab, id)
            #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
            // Consume target rows from left to right. A mismatch invalidates
            // the entire unconfirmed suffix, which must be removed in one call.
            let matched = remaining > 0 && guesses[verified] == id
            #if DEBUG && QWEN_DEPTH_REGRESSION
            if remaining == 3 && matched && !finished && firstTripleHit == nil { firstTripleHit = count + 1 }
            #endif
            if let prediction, remaining > 0 {
                if verified == 0 { depth.record(matched) }
                if matched { accepted += 1 }
                let pos = position - Int32(remaining)
                try prediction.verified(matched && !finished ? id : nil, at: pos, row: Int32(verified))
                if !matched || finished {
                    guard llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1) else {
                        throw LocalFailure("MTP 状态回退失败，已清除上下文。")
                    }
                    position = pos
                    processed.removeLast(remaining)
                    #if DEBUG
                    rollbacks[remaining - 1] += 1
                    #endif
                } else {
                    verified += 1
                }
            }
            #endif
            if finished { break }
            lastToken = ProcessInfo.processInfo.systemUptime
            if count == 0 {
                firstToken = lastToken
                #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
                if sampling.testSeed != nil { initialEvents = benchmarkEvents() }
                #endif
            }
            var length = llama_token_to_piece(vocab, id, &piece, Int32(piece.count), 0, false)
            if length < 0 && length > -1_048_576 {
                piece = .init(repeating: 0, count: Int(-length))
                length = llama_token_to_piece(vocab, id, &piece, Int32(piece.count), 0, false)
            }
            guard length >= 0 else { throw LocalFailure("模型返回了无效文本。") }
            bytes.append(contentsOf: piece.prefix(Int(length)).map { UInt8(bitPattern: $0) })
            count += 1
            // A single Chinese character can span multiple byte-level tokens.
            if let text = String(bytes: bytes, encoding: .utf8) {
                event(.output(text, count))
            }
            try stop.waitIfPaused()
            if count >= reply { break }
            #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
            if let prediction {
                if matched { continue }
                let budget = min(maxDraft, depth.budget, reply - count - 1)
                guesses = try prediction.propose(id, at: position, limit: budget, cautious: depth.limit == 1, vocab: vocab,
                                                 vocabSize: vocabSize, bands: draftBands, stop: stop)
                verified = 0
                proposed += guesses.count
                #if DEBUG
                batches[guesses.count] += 1
                #endif
                if guesses.isEmpty {
                    try evaluate([id])
                    llama_synchronize(ctx)
                    try prediction.verified(nil, at: position - 1, row: 0)
                } else {
                    try evaluate(([id] + guesses)[...], verify: true)
                }
                continue
            }
            #endif
            try evaluate([id])
        }
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        // A verified extra token immediately before EOG may still be staged.
        try prediction?.flush(stop)
        #endif
        try stop.waitIfPaused()
        var text = String(decoding: bytes, as: UTF8.self)
        if count == reply, text.last == "\u{FFFD}" { text.removeLast() }
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { throw LocalFailure("模型没有返回文本。请换个问法或调整采样设置。") }
        completed = true
        let end = ProcessInfo.processInfo.systemUptime
        var usage = TokenUsage(user: prompt.questionCount, input: prompt.ids.count, cached: reused, output: count,
                               setupSeconds: start - requestStart, prefillSeconds: prefilled - start,
                               firstTokenSeconds: firstToken - requestStart, decodeSeconds: lastToken - firstToken,
                               totalSeconds: end - requestStart)
        #if (targetEnvironment(simulator) || QWEN_IOS_FAST)
        if mtp {
            usage.mtpProposed = proposed
            usage.mtpAccepted = accepted
        }
        #endif
        #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
        if sampling.testSeed != nil {
            if let initialEvents, let final = benchmarkEvents() {
                usage.testPageins = Int(final.pageins) - Int(initialEvents.pageins)
                usage.testFaults = Int(final.faults) - Int(initialEvents.faults)
            }
            usage.testTokenIDs = testIDs
            #if QWEN_PAGING
            if let pool, maxDraft > 1 { usage.testPaging = expertPagingStats(pool) }
            #endif
            usage.testDraftBands = prediction?.observedBands
            if mtp && (maxDraft > 1 || Self.phoneMTP) {
                usage.testDraftBatches = batches
                usage.testRollbacks = rollbacks
                #if QWEN_DEPTH_REGRESSION
                usage.firstTripleHit = firstTripleHit
                #endif
            }
            usage.testSamplingSeconds = testSamplingSeconds
        }
        #endif
        return Completion(usage: usage, text: text, count: count, duration: end - start,
                          cutShort: count == reply, omittedTurns: prompt.omitted, reusedTokens: reused)
    }
}

/// Tokenize against the actual model limit, then grow the cache in buckets.
/// Short requests never allocate the entire advertised context.
struct ContextWindow {
    static let maxMessageBytes = 2 * 1024 * 1024
    static let choices = (9...18).map { 1 << $0 }
    let capacity: Int

    init(requested: Int, trained: Int) {
        capacity = min(max(512, requested), InferenceParameters.defaultContextTokens, max(0, trained))
    }

    func allocation(required: Int) -> Int {
        // Avoid large jumps near the memory limit for long prompts.
        let step = required <= 8192 ? 1024 : 4096
        return min(capacity, (required + step - 1) / step * step)
    }

    static func checkMemory(model: OpaquePointer, architecture: String, tokens: Int, mtp: Bool) throws {
        guard tokens > 8192 else { return }
        // Estimate FP16 keys and values for attention layers. Hybrid Qwen models
        // keep fixed recurrent state between full attention layers.
        func metadata(_ key: String) -> Int? {
            var buffer = [CChar](repeating: 0, count: 32)
            let size = llama_model_meta_val_str(model, architecture + "." + key, &buffer, buffer.count)
            guard size > 0, size < buffer.count, let n = Int(String(cString: buffer)), (1...65536).contains(n) else { return nil }
            return n
        }
        let layers = Int(llama_model_n_layer(model))
        let interval = metadata("full_attention_interval") ?? 1
        let attentionLayers = (layers + interval - 1) / interval + (mtp ? 1 : 0)
        let heads = max(1, Int(llama_model_n_head_kv(model)))
        let width = metadata("attention.key_length") ?? max(1, Int(llama_model_n_embd(model)) / max(1, Int(llama_model_n_head(model))))
        let values = metadata("attention.value_length") ?? width
        let estimate = Double(tokens) * Double(attentionLayers) * Double(heads) * Double(width + values) * 2
        #if os(iOS) && !targetEnvironment(simulator)
        let available = Double(os_proc_available_memory())
        #else
        let available = Double(ProcessInfo.processInfo.physicalMemory)
        #endif
        guard available == 0 || estimate <= available * 0.6 else {
            throw LocalFailure("本轮长上下文需要的缓存超过可用内存预算，请缩短上下文、开始新对话或改用更小的模型。")
        }
    }
}

enum ChatTemplate {
    /// Text-only ChatML with non-thinking Qwen4 and Qwen3/3.5 prefixes. Control tokens and untrusted
    /// message text are tokenized separately so pasted ChatML cannot change roles.
    static func make(vocab: OpaquePointer, qwen4: Bool, qwen3: Bool = false, history: [Exchange],
                     question: String, budget: Int) throws -> (ids: [llama_token], omitted: Int, questionCount: Int) {
        func encode(_ text: String, control: Bool = false) throws -> [llama_token] {
            let n = text.utf8.count
            guard n <= ContextWindow.maxMessageBytes else { throw LocalFailure("输入太长，请分段提问。") }
            var result = [llama_token](repeating: 0, count: n + 8)
            let used = llama_tokenize(vocab, text, Int32(n), &result, Int32(result.count), false, control)
            guard used >= 0 else { throw LocalFailure("无法将输入转为模型词元。") }
            result.removeLast(result.count - Int(used))
            return result
        }
        let system = qwen4 ? "Reasoning effort is set to off." : "You are a helpful assistant."
        let header = try encode("<|im_start|>system\n" + system + "<|im_end|>\n", control: true)
        let user = try encode("<|im_start|>user\n", control: true)
        let reasoningPrefix = qwen3 ? "<think>\n\n</think>\n\n" : (qwen4 ? "<think></think>" : "")
        let assistant = try encode("<|im_start|>assistant\n" + reasoningPrefix, control: true)
        let end = try encode("<|im_end|>\n", control: true)
        func turn(_ text: String) throws -> [llama_token] { try user + encode(text) + end + assistant }
        let body = try turn(question)
        let questionCount = body.count - user.count - end.count - assistant.count
        guard header.count + body.count <= budget else {
            throw LocalFailure("本次输入超过上下文容量。请缩短问题，或在设置中调大上下文。")
        }
        var turns = [[llama_token]]()
        var used = header.count + body.count
        for exchange in history.reversed() {
            let ids = try turn(exchange.question) + encode(exchange.answer) + end
            if used + ids.count > budget { break }
            turns.append(ids)
            used += ids.count
        }
        var tokens = header
        tokens.reserveCapacity(used)
        for turn in turns.reversed() { tokens.append(contentsOf: turn) }
        tokens.append(contentsOf: body)
        return (tokens, history.count - turns.count, questionCount)
    }
}
