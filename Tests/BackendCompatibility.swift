import Foundation

private actor FixtureBackend: InferenceBackend {
    nonisolated let descriptor = InferenceBackendDescriptor(id: "fixture", name: "Fixture", modelFormats: ["gguf"])
    func unload() {}
    func generate(_ request: InferenceRequest, cancellation: InferenceCancellation,
                  event: @Sendable (InferenceEvent) -> Void) throws -> InferenceResult {
        try cancellation.check()
        precondition(request.prompt == "fixture")
        precondition(request.parameters.contextTokens == 1024 && request.parameters.maxOutputTokens == 64)
        precondition(request.backendOptions["llama.cpp"]?["threads"] == .integer(3))
        event(.output("fixture", 1))
        try cancellation.check()
        return .init(text: "fixture", usage: .init(userTokens: 2, inputTokens: 3, cachedTokens: 1,
                                                 outputTokens: 2, totalSeconds: 0.5),
                     finishReason: .length, omittedTurns: 1)
    }
}

@main struct BackendCompatibilityTests {
    static func main() async throws {
        let target = 262_144
        precondition(Sampling.defaults.context == target && InferenceParameters().contextTokens == target)
        let window = ContextWindow(requested: target, trained: 524_288)
        precondition(window.capacity == target && window.allocation(required: 300) == 1024)
        precondition(window.allocation(required: 8193) >= 8193 && window.allocation(required: target) == target)
        precondition(ContextWindow(requested: target, trained: 32768).capacity == 32768)
        precondition(ContextWindow(requested: 512, trained: target).allocation(required: 400) == 512)
        let backend: any InferenceBackend = FixtureBackend()
        let settings = Sampling(context: 1024, maxReply: 64, temperature: 0, threads: 3)
        let result = try await backend.generate(url: URL(fileURLWithPath: "/fixture.gguf"), architecture: "fixture",
            history: [], question: "fixture", sampling: settings, stop: StopSignal()) { _ in }
        precondition(result.text == "fixture" && result.usage.input == 3 && result.count == 2)
        precondition(result.cutShort && result.omittedTurns == 1 && result.reusedTokens == 1)
        let signal = StopSignal()
        do {
            _ = try await backend.generate(url: URL(fileURLWithPath: "/fixture.gguf"), architecture: "fixture",
                history: [], question: "fixture", sampling: settings, stop: signal) { _ in signal.stop() }
            fatalError("Cancellation did not reach the injected backend")
        } catch is CancellationError { }
        let llama: any InferenceBackend = LlamaCppBackend()
        do {
            _ = try await llama.generate(.init(model: .init(id: "fixture", format: "unsupported"), prompt: "fixture"),
                                        cancellation: InferenceCancellation()) { _ in }
            fatalError("Unsupported format accepted")
        } catch InferenceBackendError.unsupportedModel { }
        do {
            _ = try await llama.generate(.init(model: .init(id: "fixture", format: "gguf", location: URL(fileURLWithPath: "/fixture.gguf"), architecture: "fixture"),
                prompt: "fixture", backendOptions: ["llama.cpp": ["threads": .string("invalid")]]),
                cancellation: InferenceCancellation()) { _ in }
            fatalError("Invalid options accepted")
        } catch InferenceBackendError.invalidOptions { }
        await backend.unload()
        await llama.unload()
        print("PASS: injected backend, legacy request/result translation, cancellation, unsupported model and invalid options; no model loaded")
    }
}
