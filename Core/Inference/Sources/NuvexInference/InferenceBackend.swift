import Foundation

public struct LocalFailure: LocalizedError {
    public let errorDescription: String?
    public init(_ message: String) { errorDescription = message }
}

public struct Exchange: Codable, Sendable, Equatable {
    public let question: String
    public let answer: String
    public init(question: String, answer: String) { self.question = question; self.answer = answer }
}

/// Output is the complete text prefix, not a delta. Callbacks must stay lightweight.
public enum InferenceEvent: Sendable {
    case loading
    case reading(Int, Int)
    case output(String, Int)
}

public enum InferenceOption: Codable, Sendable, Equatable {
    case boolean(Bool), integer(Int), number(Double), string(String)

    public init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if let bool = try? value.decode(Bool.self) { self = .boolean(bool) }
        else if let int = try? value.decode(Int.self) { self = .integer(int) }
        else if let number = try? value.decode(Double.self) { self = .number(number) }
        else { self = .string(try value.decode(String.self)) }
    }
    public func encode(to encoder: Encoder) throws {
        var value = encoder.singleValueContainer()
        switch self {
        case .boolean(let item): try value.encode(item)
        case .integer(let item): try value.encode(item)
        case .number(let item): try value.encode(item)
        case .string(let item): try value.encode(item)
        }
    }
}

public struct InferenceModel: Codable, Sendable, Equatable {
    public var id: String
    public var format: String
    public var location: URL?
    public var architecture: String?
    public init(id: String, format: String, location: URL? = nil, architecture: String? = nil) {
        self.id = id; self.format = format; self.location = location; self.architecture = architecture
    }
}

public struct InferenceParameters: Codable, Sendable, Equatable {
    public static let defaultContextTokens = 256 * 1024
    public var contextTokens: Int
    public var maxOutputTokens: Int
    public var temperature: Double
    public var seed: UInt32?
    public init(contextTokens: Int = Self.defaultContextTokens, maxOutputTokens: Int = 1024, temperature: Double = 0.7, seed: UInt32? = nil) {
        self.contextTokens = contextTokens; self.maxOutputTokens = maxOutputTokens
        self.temperature = temperature; self.seed = seed
    }
}

public struct InferenceRequest: Codable, Sendable, Equatable {
    public var model: InferenceModel
    public var history: [Exchange]
    public var prompt: String
    public var parameters: InferenceParameters
    /// Options are scoped to a backend ID. Other backends must not interpret them.
    public var backendOptions: [String: [String: InferenceOption]]
    public init(model: InferenceModel, history: [Exchange] = [], prompt: String,
                parameters: InferenceParameters = .init(), backendOptions: [String: [String: InferenceOption]] = [:]) {
        self.model = model; self.history = history; self.prompt = prompt
        self.parameters = parameters; self.backendOptions = backendOptions
    }
}

public struct InferenceUsage: Codable, Sendable, Equatable {
    public var userTokens: Int
    public var inputTokens: Int
    public var cachedTokens: Int
    public var outputTokens: Int
    public var setupSeconds: Double
    public var prefillSeconds: Double
    public var firstTokenSeconds: Double
    public var decodeSeconds: Double
    public var totalSeconds: Double
    public init(userTokens: Int = 0, inputTokens: Int = 0, cachedTokens: Int = 0, outputTokens: Int = 0,
                setupSeconds: Double = 0, prefillSeconds: Double = 0, firstTokenSeconds: Double = 0,
                decodeSeconds: Double = 0, totalSeconds: Double = 0) {
        self.userTokens = userTokens; self.inputTokens = inputTokens; self.cachedTokens = cachedTokens
        self.outputTokens = outputTokens; self.setupSeconds = setupSeconds; self.prefillSeconds = prefillSeconds
        self.firstTokenSeconds = firstTokenSeconds; self.decodeSeconds = decodeSeconds; self.totalSeconds = totalSeconds
    }
}

public enum InferenceFinishReason: String, Codable, Sendable { case stop, length }

public struct InferenceResult: Codable, Sendable {
    public var text: String
    public var usage: InferenceUsage
    public var finishReason: InferenceFinishReason
    public var omittedTurns: Int
    /// Optional backend-owned diagnostics; never required by another implementation.
    public var diagnostics: [String: Data]
    public init(text: String, usage: InferenceUsage = .init(), finishReason: InferenceFinishReason = .stop,
                omittedTurns: Int = 0, diagnostics: [String: Data] = [:]) {
        self.text = text; self.usage = usage; self.finishReason = finishReason
        self.omittedTurns = omittedTurns; self.diagnostics = diagnostics
    }
}

public struct InferenceBackendDescriptor: Codable, Sendable, Equatable {
    public let id: String
    public let name: String
    public let modelFormats: [String]
    public let supportsStreaming: Bool
    public init(id: String, name: String, modelFormats: [String], supportsStreaming: Bool = true) {
        self.id = id; self.name = name; self.modelFormats = modelFormats; self.supportsStreaming = supportsStreaming
    }
}

public protocol InferenceBackend: Sendable {
    var descriptor: InferenceBackendDescriptor { get }
    /// Implementations must honor cancellation, reject unsupported models, and keep cached state serialized.
    func generate(_ request: InferenceRequest, cancellation: InferenceCancellation,
                  event: @Sendable (InferenceEvent) -> Void) async throws -> InferenceResult
    func unload() async
}

public enum InferenceBackendError: Error, LocalizedError, Equatable {
    case duplicateID(String), unknownID(String), unsupportedModel(String), invalidOptions(String)
    public var errorDescription: String? {
        switch self {
        case .duplicateID(let id): return "Backend already registered: \(id)"
        case .unknownID(let id): return "Unknown backend: \(id)"
        case .unsupportedModel(let format): return "Unsupported model format: \(format)"
        case .invalidOptions(let id): return "Invalid options for backend: \(id)"
        }
    }
}

/// Composition roots explicitly register implementations; there is no silent fallback.
public struct InferenceBackendRegistry: Sendable {
    private var entries: [String: any InferenceBackend] = [:]
    public init() {}
    public mutating func register(_ backend: any InferenceBackend) throws {
        let id = backend.descriptor.id
        guard entries[id] == nil else { throw InferenceBackendError.duplicateID(id) }
        entries[id] = backend
    }
    public func backend(id: String) throws -> any InferenceBackend {
        guard let backend = entries[id] else { throw InferenceBackendError.unknownID(id) }
        return backend
    }
    public var descriptors: [InferenceBackendDescriptor] {
        entries.values.map(\.descriptor).sorted { $0.id < $1.id }
    }
}
