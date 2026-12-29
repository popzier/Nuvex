from collections import Counter

def top_k_frequent(nums, k):
    if not nums or k <= 0:
        return []
    count = Counter(nums)
    sorted_counts = sorted(count.items(), key=lambda x: (-x[1], x[0]))
    return [num for num, _ in sorted_counts[:k]]
