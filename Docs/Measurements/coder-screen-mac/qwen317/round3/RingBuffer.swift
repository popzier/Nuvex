import Foundation

struct RingBuffer<Element> {
    private var data: [Element] = []
    private var capacity: Int
    
    init(capacity: Int) {
        self.capacity = capacity
    }
    
    mutating func push(_ value: Element) {
        if data.count < capacity {
            data.append(value)
        } else {
            data.removeFirst()
            data.append(value)
        }
    }
    
    mutating func pop() -> Element? {
        if data.count == 0 {
            return nil
        }
        let value = data.removeFirst()
        return value
    }
    
    var count: Int {
        return data.count
    }
}
