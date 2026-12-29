import Foundation

struct RingBuffer<Element>: CustomStringConvertible {
    private let capacity: Int
    private var head: Int
    private var tail: Int
    private var buffer: [Element]
    
    init(capacity: Int) {
        guard capacity > 0 else {
            fatalError("Capacity must be positive")
        }
        self.capacity = capacity
        self.head = 0
        self.tail = 0
        self.buffer = Array(repeating: Element(), count: capacity)
    }
    
    mutating func push(_ value: Element) {
        guard tail < capacity else {
            tail = 0
            head = 0
        }
        buffer[tail] = value
        tail += 1
    }
    
    mutating func pop() -> Element? {
        guard tail < head else {
            return nil
        }
        return buffer[head]
    }
    
    var count: Int {
        return (tail < head) ? (head - tail) : (capacity - tail)
    }
    
    var description: String {
        return "RingBuffer(count: \(count))"
    }
}

extension RingBuffer {
    static func copy(from buffer: RingBuffer<Element>) -> RingBuffer<Element> {
        let newBuffer = RingBuffer(capacity: buffer.capacity)
        newBuffer.head = buffer.head
        newBuffer.tail = buffer.tail
        newBuffer.buffer = Array(buffer.buffer)
        return newBuffer
    }
}
