import Foundation

private struct LlamaDiagnostics: Codable {
    let usage: TokenUsage
    let duration: Double
    let reusedTokens: Int
}

/// The only adapter that translates the generic request into llama.cpp tuning.
extension LlamaCppBackend: InferenceBackend {
    nonisolated static var backendID: String { "llama.cpp" }
    nonisolated var descriptor: InferenceBackendDescriptor {
        .init(id: Self.backendID, name: "llama.cpp", modelFormats: ["gguf"])
    }

    func generate(_ request: InferenceRequest, cancellation: InferenceCancellation,
                  event: @Sendable (InferenceEvent) -> Void) throws -> InferenceResult {
        try cancellation.check()
        guard request.model.format == "gguf", let url = request.model.location, url.isFileURL,
              let architecture = request.model.architecture, !architecture.isEmpty else {
            throw InferenceBackendError.unsupportedModel(request.model.format)
        }
        var sampling = Sampling()
        if let options = request.backendOptions[Self.backendID] {
            do {
                var defaults = try JSONDecoder().decode([String: InferenceOption].self, from: JSONEncoder().encode(sampling))
                var allowed = Set(defaults.keys)
                #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
                allowed.insert("testSeed")
                #endif
                guard Set(options.keys).isSubset(of: allowed) else { throw InferenceBackendError.invalidOptions(Self.backendID) }
                defaults.merge(options) { _, value in value }
                sampling = try JSONDecoder().decode(Sampling.self, from: JSONEncoder().encode(defaults))
            }
            catch { throw InferenceBackendError.invalidOptions(Self.backendID) }
        }
        guard request.parameters.contextTokens > 0, request.parameters.maxOutputTokens > 0,
              request.parameters.temperature.isFinite, request.parameters.temperature >= 0 else {
            throw InferenceBackendError.invalidOptions(Self.backendID)
        }
        sampling.context = request.parameters.contextTokens
        sampling.maxReply = request.parameters.maxOutputTokens
        sampling.temperature = Float(request.parameters.temperature)
        #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
        sampling.testSeed = request.parameters.seed
        #else
        guard request.parameters.seed == nil else { throw InferenceBackendError.invalidOptions(Self.backendID) }
        #endif
        let stop = StopSignal(cancellation: cancellation)
        let handler = cancellation.onCancel { stop.stop() }
        defer { cancellation.removeHandler(handler) }
        let completion = try generate(url: url, architecture: architecture,
                                      history: request.history, question: request.prompt,
                                      sampling: sampling, stop: stop, event: event)
        let usage = completion.usage
        return InferenceResult(text: completion.text,
            usage: .init(userTokens: usage.user, inputTokens: usage.input, cachedTokens: usage.cached,
                         outputTokens: usage.output, setupSeconds: usage.setupSeconds, prefillSeconds: usage.prefillSeconds,
                         firstTokenSeconds: usage.firstTokenSeconds, decodeSeconds: usage.decodeSeconds, totalSeconds: usage.totalSeconds),
            finishReason: completion.cutShort ? .length : .stop, omittedTurns: completion.omittedTurns,
            diagnostics: [Self.backendID: try JSONEncoder().encode(
                LlamaDiagnostics(usage: usage, duration: completion.duration, reusedTokens: completion.reusedTokens))])
    }
}

/// Compatibility for the existing UI and benchmark tools. New backends only implement InferenceBackend.
extension InferenceBackend {
    func generate(url: URL, architecture: String, history: [Exchange], question: String,
                  sampling: Sampling, stop: StopSignal, event: @Sendable (InferenceEvent) -> Void) async throws -> Completion {
        let options = try JSONDecoder().decode([String: InferenceOption].self, from: JSONEncoder().encode(sampling))
        var parameters = InferenceParameters(contextTokens: sampling.context, maxOutputTokens: sampling.maxReply,
                                             temperature: Double(sampling.temperature))
        #if DEBUG && (targetEnvironment(simulator) || QWEN_IOS_FAST)
        parameters.seed = sampling.testSeed
        #endif
        let request = InferenceRequest(model: .init(id: url.lastPathComponent, format: "gguf", location: url, architecture: architecture),
                                       history: history, prompt: question, parameters: parameters,
                                       backendOptions: [LlamaCppBackend.backendID: options])
        let result = try await generate(request, cancellation: stop.cancellation, event: event)
        let usage: TokenUsage
        var nativeDiagnostics: LlamaDiagnostics?
        if descriptor.id == LlamaCppBackend.backendID, let data = result.diagnostics[LlamaCppBackend.backendID] {
            let value = try JSONDecoder().decode(LlamaDiagnostics.self, from: data)
            nativeDiagnostics = value
            usage = value.usage
        } else {
            let value = result.usage
            usage = TokenUsage(user: value.userTokens, input: value.inputTokens, cached: value.cachedTokens,
                               output: value.outputTokens, setupSeconds: value.setupSeconds, prefillSeconds: value.prefillSeconds,
                               firstTokenSeconds: value.firstTokenSeconds, decodeSeconds: value.decodeSeconds, totalSeconds: value.totalSeconds)
        }
        return Completion(usage: usage, text: result.text, count: result.usage.outputTokens,
                          duration: nativeDiagnostics?.duration ?? result.usage.totalSeconds,
                          cutShort: result.finishReason == .length, omittedTurns: result.omittedTurns,
                          reusedTokens: nativeDiagnostics?.reusedTokens ?? result.usage.cachedTokens)
    }
}
