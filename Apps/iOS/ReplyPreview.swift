#if QWEN_COALESCED_PREVIEWS && (targetEnvironment(simulator) || QWEN_IOS_FAST)
import Foundation

/// One buffer per request. A burst of confirmed MTP tokens can arrive before
/// SwiftUI has finished laying out the last full prefix. Keep the first
/// complete UTF-8 prefix and the most recent one until the next refresh.
final class ReplyPreview: @unchecked Sendable {
    private let lock = NSLock()
    private let present: @MainActor @Sendable (String, Int) -> Void
    private var latest: (String, Int)?
    private var queued = false
    private var closed = false
    private var next = DispatchTime.now()

    init(present: @escaping @MainActor @Sendable (String, Int) -> Void) {
        self.present = present
    }

    func submit(_ text: String, count: Int) {
        lock.withLock {
            guard !closed, count > (latest?.1 ?? 0) else { return }
            let first = latest == nil
            latest = (text, count)
            if first {
                next = .now() + .milliseconds(50)
                DispatchQueue.main.async { [weak self] in
                    guard let self, !self.lock.withLock({ self.closed }) else { return }
                    self.present(text, count)
                }
            } else if !queued {
                queued = true
                DispatchQueue.main.asyncAfter(deadline: next) { [weak self] in self?.refresh() }
            }
        }
    }

    @MainActor private func refresh() {
        let frame = lock.withLock {
            queued = false
            next = .now() + .milliseconds(50)
            return closed ? nil : latest
        }
        if let frame { present(frame.0, frame.1) }
    }

    /// Completion has its own final text. On cancellation or error the caller
    /// instead needs the last complete prefix, even if its timer hasn't fired.
    @MainActor @discardableResult func finish() -> String? {
        lock.withLock {
            closed = true
            return latest?.0
        }
    }
}
#endif
