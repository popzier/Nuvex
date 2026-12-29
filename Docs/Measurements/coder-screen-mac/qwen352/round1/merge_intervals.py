def merge_intervals(intervals):
    if not intervals:
        return []
    
    # 按 start 排序
    intervals.sort(key=lambda x: x[0])
    
    merged = []
    current_start, current_end = intervals[0]
    
    for start, end in intervals[1:]:
        if start <= current_end:
            # 重叠或相接，扩展当前区间
            current_end = max(current_end, end)
        else:
            # 不重叠，添加当前区间并重置
            merged.append([current_start, current_end])
            current_start = start
            current_end = end
    
    # 添加最后一个区间
    merged.append([current_start, current_end])
    
    return merged
