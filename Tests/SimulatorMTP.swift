// Independent iOS Simulator executable. Never linked into Nuvex.
#if !targetEnvironment(simulator)
#error("This benchmark must be built for the iOS simulator")
#endif
import Foundation
import Accelerate
import llama

typealias Token = llama_token
private func now() -> Double { ProcessInfo.processInfo.systemUptime }

// An independent workload for measuring acceptance on code. Both runners
// retain the same arithmetic control and verify against a fresh baseline.
func simulatorQuestions() throws -> [String] {
    switch ProcessInfo.processInfo.environment["QWEN_BENCH_SUITE"] ?? "chat" {
    case "chat":
        return BenchmarkPrompts.questions
    case "code":
        return BenchmarkPrompts.codeQuestions
    case "mixed":
        // Held out from the coding and writing suites used to inspect draft gaps.
        return [BenchmarkPrompts.questions[0],
                "把周一到周日的七天早餐计划整理成 JSON 数组。每项包含 day、meal、minutes 和 ingredients。每天的食材要不同，不用烤箱。只输出 JSON。",
                "假设你负责一间社区图书馆，借书高峰总有人排队。请写一份两周试验方案，解释如何分辨瓶颈在找书、登记还是归还环节，并给出可执行的调整办法。"]
    case "languages":
        return [BenchmarkPrompts.questions[0],
                "日本語で、雨の日に古い図書館の中で小さな猫を見つける物語を、会話を交えて書いてください。",
                "اكتب قصة قصيرة عن رحلة بالقطار بين مدينتين، ثم ترجمها إلى الإسبانية. استخدم جملًا قصيرة."]
    default:
        throw LocalFailure("Unknown benchmark suite")
    }
}

private enum Policy: String {
    case baseline, mtp, mtp2, mtp3, dynamic, feedback, adaptive, confident, lookup
    #if QWEN_WIDE
    case mtp4, mtp5, mtp6, mtp7, dynamic4, dynamic5, dynamic6, dynamic7
    #endif
    var usesHead: Bool { self != .baseline && self != .lookup }
    var usesHistory: Bool {
        #if QWEN_WIDE
        if self == .dynamic4 || self == .dynamic5 || self == .dynamic6 || self == .dynamic7 { return true }
        #endif
        return self == .dynamic || self == .feedback
    }
    var depth: Int {
        switch self {
        case .baseline: 0
        case .mtp, .confident: 1
        case .mtp2: 2
        case .mtp3, .dynamic, .feedback, .adaptive, .lookup: 3
        #if QWEN_WIDE
        case .mtp4, .dynamic4: 4
        case .mtp5, .dynamic5: 5
        case .mtp6, .dynamic6: 6
        case .mtp7, .dynamic7: 7
        #endif
        }
    }
}

// Diagnostic alternative. The score threshold depends only on previous
// batches' first guesses in this response. No lookahead or prompt matching.
private struct GapHistory {
    private var bits: UInt16 = 0
    private var count = 0
    var threshold: Float {
        if bits.nonzeroBitCount >= 12 { return 2 }
        return count < 16 ? 3 : 6
    }
    mutating func record(_ hit: Bool) {
        bits = (bits << 1) | (hit ? 1 : 0)
        count += 1
    }
}

// Search only the current prompt and tokens already confirmed by the target.
// Use the latest longest non-overlapping suffix with enough evidence to copy.
private func lookup(_ past: [Token], limit: Int) -> [Token] {
    let n = past.count
    guard limit > 0 && n >= 5 else { return [] }
    var length = 1, best = 0
    for end in stride(from: n-1, through: 2, by: -1) where past[end-1] == past[n-1] {
        var k = 1
        while k < min(16, end, n-end), past[end-k-1] == past[n-k-1] { k += 1 }
        if k > length {
            length = k
            best = end
            if k == 16 { break }
        }
    }
    guard length >= 2 else { return [] }
    return Array(past[best..<min(n, best + min(limit, 2*length-2))])
}

#if QWEN_DRAFT_SURVEY
// Diagnostic only. Never expose probe timings as decode throughput.
private struct Observation: Codable {
    let ids: [Token]
    let gaps: [Float]
    let seconds, thirds: [Token]
    let thirdGaps: [Float] // top 1 minus top 3, same units as gaps
    let maskHex: String // avoid loss of precision in non-Python JSON readers
}

// Greedy on increasing, non-overlapping subranges. Never edit llama's logits.
// The best token itself was already chosen by the normal sampling path.
private func runnersUp(_ p: UnsafePointer<Float>, _ size: Int32, _ best: Token,
                       _ margin: Float, _ mask: UInt64) throws -> (Token, Token, Float) {
    func excluding(_ skipped: [Token]) throws -> Token {
        var winner: Token = -1
        var score = -Float.infinity
        var start: Token = 0
        for stop in skipped + [size] {
            if start < stop {
                let offset = qwen_sim_greedy(p.advanced(by: Int(start)), stop - start)
                guard offset >= 0, offset < stop - start else { throw LocalFailure("Invalid rank") }
                let id = start + offset
                let value = p[Int(id)]
                if value > score { winner = id; score = value }
            }
            start = stop + 1
        }
        guard winner >= 0, score.isFinite else { throw LocalFailure("Missing rank") }
        return winner
    }
    let second = try excluding([best])
    let third = try excluding([min(second,best), max(second,best)])
    let a = p[Int(best)], b = p[Int(second)], c = p[Int(third)]
    guard margin.isFinite, a - b == margin, (a - c).isFinite,
          a > b || (a == b && best < second),
          b > c || (b == c && second < third),
          [best,second,third].allSatisfy({ ((mask >> Int($0 / 4096)) & 1) == 1 }) else {
        throw LocalFailure("Inconsistent draft ranks, ties or mask")
    }
    return (second, third, a - c)
}
private struct Result: Codable {
    let question: String
    let input: Int
    let tokens: [Token]
    let eog: Token?
    let draftBands: Int32
    let probes: [Observation]
}
#else
#if QWEN_EXPAND
struct CacheInterruption: Codable {
    let mode: String
    let at: Int
    let occupied, hits, batches, lookups: UInt64
    let before, after, residentBefore, residentAfter: UInt64
    let suspendSeconds: Double
    var resumedAt: Int?
    var resumeSeconds: Double?
    var intact: Bool?
    var restoredBytes: UInt64?
}

struct CacheReport: Codable {
    let mib, planes, threshold: Int32
    let bytes, occupied, batches, lookups, hits, packs, evictions, resets: UInt64
    let releasedAt, pressureAt: Int
    let before, after: UInt64
    let releaseSeconds: Double

    static func memory() throws -> (footprint: UInt64, resident: UInt64) {
        var info = task_vm_info_data_t()
        let size = MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<integer_t>.stride
        var count = mach_msg_type_number_t(size)
        let rc = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: size) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard rc == KERN_SUCCESS else { throw LocalFailure("Missing memory metrics") }
        return (info.phys_footprint, info.resident_size)
    }
}
#endif
struct Result: Codable {
    let mode: String
    let question: String
    let input: Int
    let tokens: [Token]
    let draftCalls: Int
    let targetCalls: Int
    let proposedByDepth: [Int]
    let acceptedByDepth: [Int]
    let rollbacks: [Int]
    let verifiedBatches: [Int]
    let accepted: Int
    let draftSeconds: Double
    let verifySeconds: Double
    let firstTokenSeconds: Double
    let decodeSeconds: Double
    let totalSeconds: Double
    var draftBands: Int32? = nil
    #if QWEN_PAGING
    var paging: [String: UInt64]?
    #endif
    #if QWEN_EIGHT
    var verifyByWidth: [Double]? = nil
    #endif
    #if QWEN_EXPAND
    var cache: CacheReport?
    var interruption: CacheInterruption?
    #endif
}
#endif

// Keep the two context lifetimes nested. The MTP graph borrows the main
// context's scratch buffers and both use the same CPU worker pool.
private func run(_ model: OpaquePointer, _ question: String, _ limit: Int, _ policy: Policy,
                 allowLift: Bool = true) throws -> Result {
    let mtp = policy.usesHead
    let start = now()
    guard let vocab = llama_model_get_vocab(model) else { throw LocalFailure("Missing vocabulary") }
    let prompt = try ChatTemplate.make(vocab: vocab, qwen4: true, history: [], question: question, budget: 1024 - limit)
    var p = llama_context_default_params()
    p.n_ctx = 1024
    p.n_batch = 32
    p.n_ubatch = 32
    p.n_threads = 8
    p.n_threads_batch = 8
    p.n_rs_seq = UInt32(policy.depth)
    p.n_outputs_max = UInt32(policy.depth + 1)
    p.n_outputs_max_per_seq = p.n_outputs_max
    p.offload_kqv = false
    p.op_offload = false
    var config = ggml_threadpool_params_default(p.n_threads)
    config.poll = 1
    guard let pool = ggml_threadpool_new(&config) else { throw LocalFailure("No thread pool") }
    defer { ggml_threadpool_free(pool) }
    guard let main = llama_init_from_model(model, p) else { throw LocalFailure("No target context") }
    defer { llama_free(main) }
    llama_attach_threadpool(main, pool, nil)
    let width = Int(llama_model_n_embd_nextn(model))
    var draft: OpaquePointer?
    defer { if let draft { llama_free(draft) } }
    guard llama_n_rs_seq(main) >= UInt32(policy.depth) else { throw LocalFailure("Missing rollback support") }
    if mtp {
        guard width == 8192, llama_model_n_layer_nextn(model) == 1 else {
            throw LocalFailure("Unexpected MTP dimensions or missing rollback support")
        }
        p.ctx_type = LLAMA_CONTEXT_TYPE_MTP
        p.ctx_other = main
        p.n_rs_seq = 0
        p.moe_cache_size = 0
        draft = llama_init_from_model(model, p)
        guard let draft else { throw LocalFailure("No MTP context") }
        llama_attach_threadpool(draft, pool, nil)
        llama_set_embeddings_nextn(main, true, false)
        llama_set_embeddings_nextn(draft, true, true)
    }
    guard let mb = llama_batch_ext_init(main) else { throw LocalFailure("No main batch") }
    defer { llama_batch_ext_free(mb) }
    let db = draft.flatMap { llama_batch_ext_init($0) }
    defer { if let db { llama_batch_ext_free(db) } }
    guard !mtp || db != nil else { throw LocalFailure("No draft batch") }
    let vocabSize = llama_vocab_n_tokens(vocab)
    let requested = ProcessInfo.processInfo.environment["QWEN_MTP_BANDS"]
    let bands = Int32(requested ?? "0") ?? -1
    guard requested == nil || (vocabSize == 248320 && (bands == 0 || (policy.usesHead && (1...59).contains(bands)))) else {
        throw LocalFailure("QWEN_MTP_BANDS 需要 MTP 和 1 至 59 个词表区间")
    }
    var history = qwen_sim_history()
    var gapHistory = GapHistory()
    var selected: UInt64 = 0
    #if QWEN_DRAFT_SURVEY
    guard policy == .dynamic, bands == 24 else { throw LocalFailure("Invalid probe configuration") }
    var probes = [Observation]()
    var gaps = [Float]()
    var seconds = [Token](), thirds = [Token](), thirdGaps = [Float]()
    #else
    var canExtend = false
    var firstNeedsMargin = false
    #endif
    func sample(_ ctx: OpaquePointer, _ row: Int32, gap: Float = 0) throws -> Token {
        guard let logits = llama_get_logits_ith(ctx, row) else { throw LocalFailure("Missing logits") }
        if requested != nil {
            // Check both ends of every band. A fallback without a real
            // partial projection is a failed trial, even if the IDs match.
            for i in 0..<61 {
                let active = ctx == main || bands == 0 || (selected >> i) & 1 == 1
                let a = logits[i*4096], b = logits[min((i+1)*4096, Int(vocabSize))-1]
                guard active ? (a.isFinite && b.isFinite) : (a == -.infinity && b == -.infinity) else {
                    throw LocalFailure("词表区间与请求不符，位置 \(i)")
                }
            }
            if ctx == main && bands > 0 {
                selected = qwen_sim_track(&history, logits, vocabSize, bands)
                guard selected.nonzeroBitCount == Int(bands)+1 else { throw LocalFailure("区间数量不符") }
            }
        }
        let best = qwen_sim_greedy(logits, vocabSize)
        guard best >= 0 && best < vocabSize else { throw LocalFailure("Invalid token") }
        if gap > 0 || (policy.usesHistory && ctx == draft) {
            let margin = DraftDepth.margin(logits, best, vocabSize)
            #if QWEN_DRAFT_SURVEY
            let (second, third, gap3) = try runnersUp(logits, vocabSize, best, margin, selected)
            gaps.append(margin)
            seconds.append(second)
            thirds.append(third)
            thirdGaps.append(gap3)
            #else
            canExtend = policy == .feedback ? margin >= gapHistory.threshold :
                DraftDepth.extend(margin, cautious: firstNeedsMargin)
            firstNeedsMargin = false
            #endif
            if margin < gap { return -1 }
        }
        return best
    }

    func evaluate(_ ctx: OpaquePointer, _ batch: OpaquePointer, _ ids: ArraySlice<Token>,
                  _ position: Int, _ outputs: Int, _ states: [[Float]] = []) throws {
        llama_batch_ext_clear(batch)
        for (i, token) in ids.enumerated() {
            var pos = Int32(position + i)
            let idx = llama_batch_ext_add_token(batch, 0, token)
            guard idx >= 0, llama_batch_ext_set_pos(batch, idx, &pos) else { throw LocalFailure("Position") }
            if !states.isEmpty {
                let ok = states[i].withUnsafeBufferPointer {
                    llama_batch_ext_set_embd_state(batch, idx, llama_embd(data: $0.baseAddress, n_rows: 1, n_embd: $0.count))
                }
                guard ok else { throw LocalFailure("Draft input") }
            }
            if i >= ids.count - outputs, !llama_batch_ext_set_output_logits(batch, idx, true) {
                throw LocalFailure("Logits")
            }
        }
        #if QWEN_EXPAND
        let target = ctx == main && outputs == ids.count
        if target { qwen_expand_select(pool, true) }
        defer { if target { qwen_expand_select(pool, false) } }
        #endif
        #if QWEN_WIDE
        // The draft EH projection packs four streams per token. Its eight
        // columns are not a request to verify eight main-model positions.
        let wide = ctx == main && outputs == ids.count && ids.count > 4 && ids.count <= 8
        if wide { qwen_wide_set(pool, Int32(ids.count)) }
        defer { if wide { qwen_wide_set(pool, 0) } }
        #endif
        let status = ctx == draft && selected != 0 && outputs > 0
            ? qwen_sim_draft_decode(ctx, batch, selected)
            : llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
        guard status == 0 else { throw LocalFailure("Decode") }
        llama_synchronize(ctx)
    }
    func hidden(_ i: Int) throws -> [Float] {
        guard let ptr = llama_get_embeddings_nextn_ith(main, Int32(i)) else { throw LocalFailure("NextN state") }
        return Array(UnsafeBufferPointer(start: ptr, count: width))
    }
    var h = [Float](repeating: 0, count: width)
    for offset in stride(from: 0, to: prompt.ids.count, by: 32) {
        let end = min(offset + 32, prompt.ids.count)
        let ids = prompt.ids[offset..<end]
        try evaluate(main, mb, ids, offset, end == prompt.ids.count ? 1 : 0)
        if let draft, let db {
            var states = [h]
            for i in 0..<(ids.count - 1) { states.append(try hidden(i)) }
            h = try hidden(ids.count - 1)
            try evaluate(draft, db, ids, offset, 0, states)
        }
    }
    #if QWEN_DEPTH
    // Keep prompt GEMM and the last partial prompt batch unchanged.
    qwen_depth_enable(pool, policy.depth > 1)
    defer { qwen_depth_enable(pool, false) }
    #endif
    #if QWEN_EXPAND
    let env = ProcessInfo.processInfo.environment
    let mode = env["QWEN_EXPAND_VM"] ?? "drop"
    let configure = mode == "drop" ? qwen_expand_configure : qwen_expand_configure_purgeable
    guard let mib = Int32(env["QWEN_EXPAND_MIB"] ?? "0"), mib >= 0,
          let planes = Int32(env["QWEN_EXPAND_PLANES"] ?? "3"),
          let threshold = Int32(env["QWEN_EXPAND_THRESHOLD"] ?? "2"),
          let pressure = Int(env["QWEN_EXPAND_PRESSURE"] ?? "0"), pressure >= 0,
          mode == "drop" || (["volatile", "empty"].contains(mode) && mib > 0 && pressure > 0),
          mib == 0 || configure(pool, mib, planes, threshold)
    else { throw LocalFailure("Invalid cache configuration") }
    var cache: CacheReport?
    var event: CacheInterruption?
    func releaseCache(at count: Int) throws -> CacheReport {
        let s = qwen_expand_read(pool)
        let before = try CacheReport.memory().footprint
        let release = now()
        guard qwen_expand_release(pool) else { throw LocalFailure("Cache release failed") }
        let elapsed = now() - release
        let after = try CacheReport.memory().footprint
        guard qwen_expand_read(pool).bytes == 0 else { throw LocalFailure("Cache still attached") }
        return CacheReport(mib: mib, planes: planes, threshold: threshold,
                           bytes: s.bytes, occupied: s.occupied, batches: s.batches,
                           lookups: s.lookups, hits: s.hits, packs: s.packs,
                           evictions: s.evictions, resets: s.resets,
                           releasedAt: count, pressureAt: pressure,
                           before: before, after: after, releaseSeconds: elapsed)
    }
    #endif
    var tokens = [Token]()
    var first = 0.0, last = 0.0, draftTime = 0.0, verifyTime = 0.0
    #if QWEN_EIGHT
    var byWidth = [Double](repeating: 0, count: policy.depth + 1)
    #endif
    var pos = prompt.ids.count
    var proposed = [Int](repeating: 0, count: policy.depth)
    var accepted = proposed, rolled = proposed
    var batches = [Int](repeating: 0, count: policy.depth+1)
    var pendingIDs = [Token]()
    var pendingStates = [[Float]]()
    func emit(_ token: Token) -> Bool {
        if llama_vocab_is_eog(vocab, token) { return false }
        last = now()
        if tokens.isEmpty { first = last }
        tokens.append(token)
        return tokens.count < limit
    }
    var x = try sample(main, -1)
    var historyDepth = DraftDepth()
    generate: while emit(x) {
        #if QWEN_EXPAND
        // Simulate memory pressure only at a safe, synchronized boundary.
        if pressure > 0 && tokens.count >= pressure && cache == nil {
            if mode == "drop" {
                cache = try releaseCache(at: tokens.count)
            } else if event == nil {
                let stats = qwen_expand_read(pool)
                let before = try CacheReport.memory()
                let startSuspend = now()
                guard qwen_expand_suspend(pool, mode == "empty") else { throw LocalFailure("Cannot suspend cache") }
                let elapsed = now() - startSuspend
                let after = try CacheReport.memory()
                event = CacheInterruption(mode: mode, at: tokens.count, occupied: stats.occupied,
                                          hits: stats.hits, batches: stats.batches, lookups: stats.lookups,
                                          before: before.footprint, after: after.footprint,
                                          residentBefore: before.resident, residentAfter: after.resident,
                                          suspendSeconds: elapsed)
            } else if tokens.count - pressure >= 64 && event?.resumedAt == nil {
                guard event?.lookups == qwen_expand_read(pool).lookups else { throw LocalFailure("Used suspended cache") }
                let startResume = now()
                let retained = qwen_expand_resume(pool)
                let elapsed = now() - startResume
                guard retained >= 0 else { throw LocalFailure("Cannot resume cache") }
                event?.resumedAt = tokens.count
                event?.intact = retained == 1
                event?.restoredBytes = qwen_expand_read(pool).occupied
                event?.resumeSeconds = elapsed
            }
        }
        #endif
        let begin = now()
        #if QWEN_DRAFT_SURVEY
        let depthLimit = 7
        gaps.removeAll(keepingCapacity: true)
        seconds.removeAll(keepingCapacity: true)
        thirds.removeAll(keepingCapacity: true)
        thirdGaps.removeAll(keepingCapacity: true)
        #else
        let limitHistory = policy.usesHistory && policy != .feedback
        let historyBudget = allowLift ? historyDepth.budget : historyDepth.limit
        let depthLimit = limitHistory && historyBudget == 1 ? 1 : policy.depth
        firstNeedsMargin = limitHistory && historyDepth.limit == 1
        #endif
        let maxDraft = min(depthLimit, limit - tokens.count - 1)
        var guesses = [Token]()
        if let draft, let db, maxDraft > 0 {
            pendingIDs.append(x)
            pendingStates.append(h)
            try evaluate(draft, db, pendingIDs[...], pos + 1 - pendingIDs.count, 1, pendingStates)
            pendingIDs.removeAll(keepingCapacity: true)
            pendingStates.removeAll(keepingCapacity: true)
            var draftRows = 1
            for depth in 0..<maxDraft {
                let next = try sample(draft, -1, gap: policy == .adaptive || policy == .confident ? 1.5 : 0)
                if next < 0 { break }
                guesses.append(next)
                #if !QWEN_DRAFT_SURVEY
                if policy.usesHistory && !canExtend { break }
                #endif
                if depth+1 == maxDraft || llama_vocab_is_eog(vocab, next) { break }
                guard let state = llama_get_embeddings_nextn_ith(draft, -1) else {
                    throw LocalFailure("Missing draft state")
                }
                let copy = Array(UnsafeBufferPointer(start: state, count: width))
                try evaluate(draft, db, [next], pos+depth+1, 1, [copy])
                draftRows += 1
            }
            // Even for a match, speculative rows used draft hidden states.
            // Drop them before replaying accepted tokens with true states.
            if draftRows > 1 && !llama_memory_seq_rm(llama_get_memory(draft), 0, Int32(pos+1), -1) {
                throw LocalFailure("Draft rollback failed")
            }
        } else if policy == .lookup && maxDraft > 0 {
            guesses = lookup(prompt.ids + tokens, limit: maxDraft)
        }
        #if QWEN_DRAFT_SURVEY
        // Probe every confirmed prefix, including positions normally skipped
        // by successful lookahead. Only the target's next decision advances
        // the sequence. The speculative draft states were rolled back above.
        guard guesses.count == gaps.count else { throw LocalFailure("Incomplete draft probe") }
        probes.append(Observation(ids: guesses, gaps: gaps, seconds: seconds, thirds: thirds,
                                  thirdGaps: thirdGaps, maskHex: String(selected, radix: 16)))
        guesses.removeAll()
        #endif
        for i in guesses.indices { proposed[i] += 1 }
        let verify = now()
        draftTime += verify - begin
        batches[guesses.count] += 1
        let ids = [x] + guesses
        try evaluate(main, mb, ids[...], pos, ids.count)
        var keep = 0
        while true {
            let target = try sample(main, Int32(keep - ids.count))
            if keep == guesses.count || target != guesses[keep] {
                x = target
                break
            }
            accepted[keep] += 1
            keep += 1
            guard emit(target) else {
                let duration = now() - verify
                verifyTime += duration
                #if QWEN_EIGHT
                byWidth[guesses.count] += duration
                #endif
                break generate
            }
        }
        if policy.usesHistory, !guesses.isEmpty {
            historyDepth.record(keep > 0)
            if policy == .feedback { gapHistory.record(keep > 0) }
        }
        if mtp {
            for i in 0..<keep {
                pendingIDs.append(guesses[i])
                pendingStates.append(try hidden(i))
            }
            h = try hidden(keep)
        }
        pos += 1 + keep
        if keep < guesses.count {
            // Hybrid recurrent rollback is single-use for the entire tail.
            guard llama_memory_seq_rm(llama_get_memory(main), 0, Int32(pos), -1) else {
                throw LocalFailure("Target rollback failed")
            }
            rolled[guesses.count - keep - 1] += 1
        }
        let duration = now() - verify
        verifyTime += duration
        #if QWEN_EIGHT
        byWidth[guesses.count] += duration
        #endif
    }
    guard !tokens.isEmpty else { throw LocalFailure("Empty output") }
    #if QWEN_DRAFT_SURVEY
    return Result(question: question, input: prompt.ids.count, tokens: tokens,
                  eog: llama_vocab_is_eog(vocab, x) ? x : nil, draftBands: bands, probes: probes)
    #else
    let result = Result(mode: policy.rawValue, question: question, input: prompt.ids.count,
                  tokens: tokens, draftCalls: proposed.reduce(0, +), targetCalls: batches.reduce(0, +),
                  proposedByDepth: proposed, acceptedByDepth: accepted, rollbacks: rolled,
                  verifiedBatches: batches, accepted: accepted.reduce(0, +), draftSeconds: draftTime,
                  verifySeconds: verifyTime, firstTokenSeconds: first - start, decodeSeconds: last - first,
                  totalSeconds: now() - start, draftBands: requested == nil ? nil : bands)
    #if QWEN_PAGING
    var measured = result
    measured.paging = expertPagingStats(pool)
    return measured
    #elseif QWEN_EIGHT
    var measured = result
    measured.verifyByWidth = byWidth
    return measured
    #elseif QWEN_EXPAND
    var measured = result
    measured.cache = try cache ?? releaseCache(at: tokens.count)
    measured.interruption = event
    return measured
    #else
    return result
    #endif
    #endif
}

@main
struct BenchmarkMTP {
    static func main() {
        do {
            let args = CommandLine.arguments
            guard args.count == 4, let limit = Int(args[2]), (3...512).contains(limit) else {
                throw LocalFailure("Invalid arguments")
            }
            #if DFLASH
            let policy = Policy.baseline
            #else
            guard let policy = Policy(rawValue: args[3]) else { throw LocalFailure("Unknown policy") }
            #endif
            llama_backend_init()
            defer { llama_backend_free() }
            var p = llama_model_default_params()
            p.load_mode = LLAMA_LOAD_MODE_MMAP
            p.lazy_mode = LLAMA_LAZY_MODE_ON
            p.use_extra_bufts = true
            p.n_gpu_layers = 0
            p.load_mtp = policy.usesHead
            guard let model = llama_model_load_from_file(args[1], p) else { throw LocalFailure("Cannot load model") }
            defer { llama_model_free(model) }
            #if QWEN_RESIDENT
            // Reuse one loader mapping. Each invocation of run still opens a
            // fresh pair of contexts and resets the activation history.
            guard policy == .dynamic, DraftDepth.allowLift, limit == 256 else {
                throw LocalFailure("Invalid resident control")
            }
            let prompts = try simulatorQuestions()
            struct Trial: Encodable {
                let name: String
                let rows: [Result]
            }
            #if QWEN_GATE_TRIAL
            let trials = ["warm", "base1", "gate1", "both1", "both2", "gate2", "base2"]
            #else
            let trials = ["warm", "base1", "lift1", "new1", "new2", "lift2", "base2"]
            #endif
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            for trial in trials {
                #if QWEN_GATE_TRIAL
                qwen_gate_switch(trial.hasPrefix("both") ? 3 : trial.hasPrefix("gate") ? 1 : 0)
                let extended = true
                #else
                qwen_linear_switch(trial.hasPrefix("new") ? 3 : 0)
                let extended = trial.hasPrefix("new") || trial.hasPrefix("lift")
                #endif
                let rows = try prompts.map { try run(model, $0, limit, policy, allowLift: extended) }
                guard rows.first?.tokens == [20] else { throw LocalFailure("Arithmetic control failed") }
                let data = try encoder.encode(Trial(name: trial, rows: rows))
                FileHandle.standardOutput.write(data + Data([10]))
            }
            #else
            #if DFLASH
            let results = try runDFlash(model, limit: limit, mode: args[3])
            #else
            let results = try simulatorQuestions().map { try run(model, $0, limit, policy) }
            #endif
            var five: Token = 0
            guard let vocab = llama_model_get_vocab(model),
                  llama_tokenize(vocab, "5", 1, &five, 1, false, false) == 1,
                  results.first?.tokens == [five] else { throw LocalFailure("Expected 5 on arithmetic prompt") }
            #if QWEN_METAL_PROJECTION
            // The Metal experiment never supplies a token to the decoder.
            // Keep the model and the captured output weight storage alive.
            try profileMetal()
            #endif
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
            FileHandle.standardOutput.write(try encoder.encode(results))
            #endif
        } catch {
            fputs("\(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }
}
