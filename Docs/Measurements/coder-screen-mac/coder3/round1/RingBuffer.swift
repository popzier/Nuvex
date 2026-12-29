import Foundation

struct RingBuffer<Element> {
    private var buffer: [Element]
    private var head: Int
    private var count: Int

    init(capacity: Int) {
        buffer = Array(repeating: Element(), count: capacity)
        head = 0
        count = 0
    }

    mutating func push(_ value: Element) {
        buffer[head] = value
        head = (head + 1) % buffer.count
        if count < buffer.count {
            count += 1
        }
    }

    mutating func pop() -> Element? {
        guard count > 0 else { return nil }
        let value = buffer[head]
        head = (head + 1) % buffer.count
        count -= 1
        return value
    }
}
