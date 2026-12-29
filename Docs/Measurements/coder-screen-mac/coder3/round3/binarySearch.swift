func binarySearch(_ values: [Int], target: Int) -> Int {
    var left = 0
    var right = values.count - 1
    
    while left <= right {
        let mid = left + (right - left) / 2
        
        if values[mid] == target {
            // 如果找到目标值，检查是否是第一个出现的位置
            if mid == 0 || values[mid - 1] != target {
                return mid
            }
            // 否则继续在左半部分查找
            right = mid - 1
        } else if values[mid] < target {
            left = mid + 1
        } else {
            right = mid - 1
        }
    }
    
    return -1
}
