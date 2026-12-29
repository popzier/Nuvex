from collections import Counter
from typing import List

def top_k_frequent(nums: List[int], k: int) -> List[int]:
    if k <= 0 or len(nums) == 0:
        return []
    
    count = Counter(nums)
    sorted_items = sorted(count.items(), key=lambda x: (-x[1], x[0]))
    
    return [item[0] for item in sorted_items[:k]]
