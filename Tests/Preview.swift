import Foundation

@main struct PreviewTest {
    @MainActor final class Log {
        var frames = [(String, Int)]()
        func buffer() -> ReplyPreview {
            ReplyPreview { [self] text, count in
                precondition(count > (frames.last?.1 ?? 0))
                frames.append((text, count))
            }
        }

        func waitFor(_ count: Int) async throws {
            let deadline = ContinuousClock.now + .seconds(3)
            while frames.last?.1 != count {
                precondition(ContinuousClock.now < deadline, "preview was never delivered")
                try await Task.sleep(for: .milliseconds(5))
            }
        }
    }

    @MainActor static func main() async throws {
        let burst = Log()
        let buffer = burst.buffer()
        // Model a character spanning three byte-level tokens, and a burst
        // of MTP hits before MainActor gets a chance to drain the queue.
        let bytes = Array("你".utf8)
        for end in 1...bytes.count {
            if let prefix = String(bytes: bytes.prefix(end), encoding: .utf8) {
                buffer.submit(prefix, count: end)
            }
        }
        for n in 4...256 { buffer.submit("你\(n)", count: n) }
        buffer.submit("old", count: 7)
        try await burst.waitFor(256)
        precondition(burst.frames.count == 2 && burst.frames.first?.0 == "你")
        precondition(burst.frames.last?.0 == "你256")
        // The next token still arrives after a quiet period.
        await Task.detached { buffer.submit("你257", count: 257) }.value
        try await burst.waitFor(257)
        precondition(buffer.finish() == "你257")

        let cancelled = Log()
        let interrupted = cancelled.buffer()
        interrupted.submit("主", count: 1)
        try await cancelled.waitFor(1)
        interrupted.submit("主模型", count: 3)
        precondition(interrupted.finish() == "主模型")
        interrupted.submit("迟到的回调", count: 4)

        let completed = Log()
        let single = completed.buffer()
        single.submit("5", count: 1)
        precondition(single.finish() == "5")
        precondition(completed.buffer().finish() == nil)
        try await Task.sleep(for: .milliseconds(120))
        precondition(completed.frames.isEmpty && cancelled.frames.count == 1)
        print("首个完整字符、突发合并、末尾刷新、中断取回、空回复和单词元结束均通过。")
    }
}
