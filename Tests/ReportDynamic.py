"""Measure where the time of actual, variable-width verification batches goes."""
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
import sys

from CompareMTP import load
from ReportPaging import task_reference, read_run

GROUPS = ['路由专家矩阵及融合激活', '循环状态', '主词表', '超连接投影', '线性注意力投影',
          '全注意力投影', '路由打分', '共享专家投影', '索引投影', 'PLE 投影', '其余', '未归类']
EXPECTED = [80, 30, 1, 162, 90, 40, 40, 160, 11, 2, 1619, 0]


def sample(line):
    fields = line.split('|')
    if len(fields) != 26 or fields[0] != 'DYNAMIC_GRAPH' or fields[1] not in ('1', '2', '3', '4'):
        raise ValueError('采样格式或验证宽度无效')
    width = int(fields[1])
    counts = list(map(int, fields[2::2]))
    times = list(map(float, fields[3::2]))
    if counts != EXPECTED:
        raise ValueError(f'{width} 行图的实测调度次数不符 {counts}')
    if any(not isfinite(t) or t < 0 or (t > 0) != bool(n) for t, n in zip(times, counts)):
        raise ValueError('采样时间无效')
    return width, times


def parse(lines, rows):
    groups = defaultdict(list)
    pos = 0
    for i, row in enumerate(rows):
        hist = Counter()
        total = 0
        for line in lines[pos:pos+row['targetCalls']]:
            width, times = sample(line)
            total += sum(times)
            hist[width] += 1
            if i:  # Exclude the arithmetic control only after verifying it.
                groups[width].append(times)
        if [hist[n] for n in range(1, 5)] != row['verifiedBatches']:
            raise ValueError('采样宽度与主程序记录不一致')
        if not isfinite(row['verifySeconds']) or total > 1e6 * row['verifySeconds'] + 1:
            raise ValueError('采样耗时超过验证耗时')
        pos += row['targetCalls']
    if len(lines) != pos:
        raise ValueError('图记录存在重复或缺失')
    return groups


def report(folder):
    results = []
    for task, name in [('code', '编程'), ('chat', '写作归纳')]:
        path = folder / (task + '.json')
        long = read_run(path, 'down', *task_reference(task))
        groups = parse((folder / (task + '.txt')).read_text().splitlines(), load(path, False))
        intervals = sum(len(r['tokens'])-1 for r in long)
        draft = sum(r['draftSeconds'] for r in long)
        verify = sum(r['verifySeconds'] for r in long)
        batches = sum(r['targetCalls'] for r in long)
        graphs = [g for gs in groups.values() for g in gs]
        costs = [sum(col) / 1e6 for col in zip(*graphs)]
        # The validation timer also includes the final stop check, state
        # copies, sampling and rollback. Preserve these in the estimates.
        remainder = verify - sum(costs)
        allowance = intervals / 200 - draft
        print(f'{name} {intervals} 个输出间隔，{batches} 批。草稿共 {draft:.4f} s，'
              f'验证图 {sum(costs):.4f} s，图外验证 {remainder:.4f} s。去掉路由专家矩阵及融合激活后估算 '
              f'{intervals / (draft + verify - costs[0]):.2f} token/s，'
              f'同时去掉草稿与词表后 {intervals/(verify-costs[0]-costs[2]):.2f} token/s。')
        print(f'保持草稿耗时，达到 200 token/s 每批还有 {allowance * 1000 / batches:.3f} ms。')
        print(f'按行数分组的批数和平均时间 {[(k, len(g), round(sum(map(sum,g)) / len(g) / 1000,3)) for k,g in sorted(groups.items())]}')
        print('验证阶段进程调入', sum(r['paging']['pageins'] for r in long))
        results.append((batches, costs))
    print('| 每批计算 | 编程 ms | 占比 | 写作归纳 ms | 占比 |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for i, name in enumerate(GROUPS[:-1] + ['总计']):
        cells = []
        for batches, costs in results:
            value = costs[i] if i < len(costs)-1 else sum(costs)
            cells += [f'{1000*value/batches:.3f}', f'{value/sum(costs):.1%}']
        print('| ' + ' | '.join([name] + cells) + ' |')


if __name__ == '__main__':
    report(Path(sys.argv[1]))
