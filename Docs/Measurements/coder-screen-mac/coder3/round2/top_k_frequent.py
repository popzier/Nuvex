from collections import Counter

def top_k_frequent(nums, k):
    if k <= 0 or not nums:
        return []
    
    # Count the frequency of each number
    frequency = Counter(nums)
    
    # Sort the numbers by frequency and then by number itself
    sorted_nums = sorted(frequency.items(), key=lambda x: (-x[1], x[0]))
    
    # Extract the top k numbers
    top_k = [num for num, _ in sorted_nums[:k]]
    
    return top_k
