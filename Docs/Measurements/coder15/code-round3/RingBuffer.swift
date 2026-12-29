struct RingBuffer<Element> {
    private var buffer: [Element]
    private var head: Int
    private var tail: Int
    private var capacity: Int

    init(capacity: Int) {
        self.buffer = Array(repeating: Element(), count: capacity)
        self.head = 0
        self.tail = 0
        self.capacity = capacity
    }

    mutating func push(_ value: Element) {
        if tail == capacity {
            tail = 0
        }
        buffer[tail] = value
        tail += 1
    }

    mutating func pop() -> Element? {
        if head == tail {
            return nil
        }
        let value = buffer[head]
        head += 1
        if head == capacity {
            head = 0
        }
        return value
    }

    var count: Int {
        return tail - head
    }
}
