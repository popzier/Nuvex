from collections import Counter

def top_k_frequent(nums, k):
    if not nums or k <= 0:
        return []
    
    # 统计每个数字出现的次数
    count = Counter(nums)
    
    # 按出现次数从多到少排序，次数相同时按整数从小到大
    sorted_count = sorted(count.items(), key=lambda x: (-x[1], x[0]))
    
    # 取前 k 个元素
    return [item[0] for item in sorted_count[:k]]
