func binarySearch(_ values: [Int], target: Int) -> Int {
    var left = 0
    var right = values.count - 1
    
    while left <= right {
        let mid = left + (right - left) / 2
        
        if values[mid] == target {
            return mid
        } else if values[mid] < target {
            left = mid + 1
        } else {
            right = mid - 1
        }
    }
    
    return -1
}
