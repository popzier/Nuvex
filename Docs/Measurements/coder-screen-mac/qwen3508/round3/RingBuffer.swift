struct RingBuffer<Element> {
    private var capacity: Int
    private var buffer: [Element]
    private var index: Int
    private var count: Int

    init(capacity: Int) {
        self.capacity = capacity
        self.buffer = [0]
        self.index = 0
        self.count = 0
    }

    mutating func push(_ value: Element) {
        if index < capacity {
            buffer.insert(value, index)
            index += 1
            count += 1
        } else {
            // 溢出处理：覆盖最老的值
            buffer.insert(value, 0)
            index = 0
            count = 0
        }
    }

    mutating func pop() -> Element? {
        if index > 0 {
            let value = buffer.removeLast()
            index -= 1
            count -= 1
            return value
        }
        return nil
    }

    var count: Int {
        count
    }
}
