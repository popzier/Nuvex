import Foundation

/// The app chooses implementations here; conversation state only sees InferenceBackend.
enum InferenceComposition {
    static func localBackend() -> any InferenceBackend {
        var registry = InferenceBackendRegistry()
        do {
            try registry.register(LlamaCppBackend())
            return try registry.backend(id: LlamaCppBackend.backendID)
        } catch {
            preconditionFailure("Invalid built-in inference backend registration: \(error)")
        }
    }
}
