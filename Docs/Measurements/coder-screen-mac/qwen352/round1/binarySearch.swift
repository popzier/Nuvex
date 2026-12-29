func binarySearch(_ values: [Int], target: Int) -> Int {
    guard !values.isEmpty else { return -1 }
    
    var left = 0
    var right = values.count - 1
    
    while left <= right {
        let mid = left + (right - left) / 2
        if values[mid] == target {
            return findFirstOccurrence(values, target, left, right)
        } else if values[mid] < target {
            left = mid + 1
        } else {
            right = mid - 1
        }
    }
    
    return -1
}

func findFirstOccurrence(_ values: [Int], target: Int, left: Int, right: Int) -> Int {
    var left = left
    var right = right
    
    while left < right {
        let mid = left + (right - left) / 2
        if values[mid] == target {
            right = mid
        } else if values[mid] < target {
            left = mid + 1
        } else {
            right = mid
        }
    }
    
    return left
}
