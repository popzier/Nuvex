import Foundation

/// Platform-independent cancellation. Native adapters may register their own abort flag.
public final class InferenceCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var handlers: [UUID: @Sendable () -> Void] = [:]
    private let suspension = NSCondition()
    private var suspended = false
    public init() {}
    public var isCancelled: Bool { lock.withLock { cancelled } }
    public func check() throws {
        if isCancelled || Task.isCancelled { throw CancellationError() }
    }
    public func cancel() {
        let callbacks: [@Sendable () -> Void] = lock.withLock {
            guard !cancelled else { return [] }
            cancelled = true
            let callbacks = Array(handlers.values)
            handlers.removeAll()
            return callbacks
        }
        resume()
        // Never invoke client/native code while holding the lock.
        callbacks.forEach { $0() }
    }
    @discardableResult public func onCancel(_ handler: @escaping @Sendable () -> Void) -> UUID {
        let id = UUID()
        let notify = lock.withLock {
            if cancelled { return true }
            handlers[id] = handler
            return false
        }
        if notify { handler() }
        return id
    }
    public func removeHandler(_ id: UUID) { _ = lock.withLock { handlers.removeValue(forKey: id) } }
    public func pause() {
        suspension.lock()
        if !isCancelled { suspended = true }
        suspension.unlock()
    }
    public func resume() {
        suspension.lock(); suspended = false; suspension.broadcast(); suspension.unlock()
    }
    /// Only native worker threads wait here; UI/actor lifecycle handlers never block.
    public func waitIfPaused() throws {
        suspension.lock()
        while suspended && !isCancelled && !Task.isCancelled {
            _ = suspension.wait(until: Date().addingTimeInterval(0.25))
        }
        suspension.unlock()
        try check()
    }
}
