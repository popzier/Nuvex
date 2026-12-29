def merge_intervals(intervals):
    if not intervals:
        return []

    # 按 start 排序
    intervals.sort(key=lambda x: x[0])

    merged = [intervals[0]]

    for interval in intervals[1:]:
        if interval[0] <= merged[-1][1]:
            # 合并重叠或端点相接的区间
            merged[-1][1] = max(merged[-1][1], interval[1])
        else:
            # 添加新的区间
            merged.append(interval)

    return merged
