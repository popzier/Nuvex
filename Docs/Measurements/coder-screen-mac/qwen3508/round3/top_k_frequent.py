def top_k_frequent(nums, k):
    if not nums or k <= 0:
        return []
    
    from collections import Counter
    counts = Counter(nums)
    
    # Sort by frequency descending, then by value ascending
    sorted_counts = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    
    # Take top k distinct elements
    return [item[0] for item in sorted_counts[:k]]
