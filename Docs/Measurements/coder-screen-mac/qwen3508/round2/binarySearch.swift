import Foundation

func binarySearch(_ values: [Int], target: Int) -> Int {
    guard !values.isEmpty else {
        return -1
    }

    let left = 0
    let right = values.count - 1

    while left <= right {
        let mid = (left + right) / 2
        guard mid >= 0 && mid < values.count else {
            return -1
        }

        guard values[mid] == target else {
            if mid == 0 {
                return -1
            }
            right = mid - 1
        } else {
            left = mid + 1
        }
    }

    return -1
}
