import Foundation
import XCTest
@testable import NuvexInference

private final class EventLog: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [String] = []
    func append(_ text: String) { lock.withLock { items.append(text) } }
    var values: [String] { lock.withLock { items } }
}

/// Proves a backend can compile and run without llama, Metal, UIKit or a model file.
private actor FixtureBackend: InferenceBackend {
    nonisolated let descriptor = InferenceBackendDescriptor(id: "fixture", name: "Fixture", modelFormats: ["fixture"])
    private var resident = false
    func generate(_ request: InferenceRequest, cancellation: InferenceCancellation,
                  event: @Sendable (InferenceEvent) -> Void) async throws -> InferenceResult {
        try cancellation.check()
        guard request.model.format == "fixture" else { throw InferenceBackendError.unsupportedModel(request.model.format) }
        resident = true
        event(.loading)
        event(.output("hello", 1))
        await Task.yield()
        try cancellation.check()
        event(.output("hello world", 2))
        return .init(text: "hello world", usage: .init(inputTokens: 3, outputTokens: 2))
    }
    func unload() { resident = false }
    func isResident() -> Bool { resident }
}

final class BackendTests: XCTestCase {
    func testPauseResumesWithoutCancelling() async throws {
        let token = InferenceCancellation(), log = EventLog()
        token.pause()
        let task = Task.detached { try token.waitIfPaused(); log.append("resumed") }
        try await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertTrue(log.values.isEmpty)
        XCTAssertFalse(token.isCancelled)
        token.resume()
        try await task.value
        XCTAssertEqual(log.values,["resumed"])
    }

    func testCancellationWakesPausedWorker() async throws {
        let token = InferenceCancellation()
        token.pause()
        let task = Task.detached { try token.waitIfPaused() }
        token.cancel()
        do { try await task.value; XCTFail("Paused worker should cancel") }
        catch is CancellationError {} catch { throw error }
    }

    func testBackendWithoutNativeDependencies() async throws {
        let backend = FixtureBackend()
        var registry = InferenceBackendRegistry()
        try registry.register(backend)
        let selected = try registry.backend(id: "fixture")
        let events = EventLog()
        let request = InferenceRequest(model: .init(id: "test", format: "fixture"), prompt: "greet")
        let result = try await selected.generate(request, cancellation: InferenceCancellation()) {
            if case .output(let text, _) = $0 { events.append(text) }
        }
        XCTAssertEqual(result.text, "hello world")
        XCTAssertEqual(result.usage.outputTokens, 2)
        XCTAssertEqual(events.values, ["hello", "hello world"])
        let before = await backend.isResident()
        XCTAssertTrue(before)
        await selected.unload()
        let after = await backend.isResident()
        XCTAssertFalse(after)
    }

    func testRegistryDoesNotFallbackOrReplaceExistingBackend() throws {
        var registry = InferenceBackendRegistry()
        try registry.register(FixtureBackend())
        XCTAssertThrowsError(try registry.register(FixtureBackend())) {
            XCTAssertEqual($0 as? InferenceBackendError, .duplicateID("fixture"))
        }
        XCTAssertThrowsError(try registry.backend(id: "missing")) {
            XCTAssertEqual($0 as? InferenceBackendError, .unknownID("missing"))
        }
    }

    func testCancellationBeforeAndDuringGeneration() async throws {
        let token = InferenceCancellation()
        token.cancel()
        do {
            _ = try await FixtureBackend().generate(.init(model: .init(id: "a", format: "fixture"), prompt: "a"),
                                                    cancellation: token) { _ in XCTFail("Cancelled request emitted output") }
            XCTFail("Cancelled request succeeded")
        } catch is CancellationError { }
        let active = InferenceCancellation()
        do {
            _ = try await FixtureBackend().generate(.init(model: .init(id: "a", format: "fixture"), prompt: "a"),
                                                    cancellation: active) { event in
                if case .output = event { active.cancel() }
            }
            XCTFail("Cancelled generation succeeded")
        } catch is CancellationError { }
    }

    func testCancellationHandlersAreReentrantAndFireOnce() {
        let token = InferenceCancellation()
        let calls = EventLog()
        let removed = token.onCancel { calls.append("removed") }
        token.removeHandler(removed)
        token.onCancel { if token.isCancelled { calls.append("cancelled") } }
        token.cancel(); token.cancel()
        token.onCancel { calls.append("late") }
        XCTAssertEqual(calls.values, ["cancelled", "late"])
    }

    func testRequestRoundTripPreservesBackendOptions() throws {
        let request = InferenceRequest(model: .init(id: "test", format: "fixture"), prompt: "a",
            backendOptions: ["fixture": ["threads": .integer(4), "enabled": .boolean(false), "scale": .number(0.7), "mode": .string("cpu")]])
        XCTAssertEqual(try JSONDecoder().decode(InferenceRequest.self, from: JSONEncoder().encode(request)), request)
    }
}
