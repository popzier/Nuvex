"""Read TraceOther's graph and operation rows. Run from the project root."""
import argparse
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path('Tests').resolve()))
from CompareMTP import HISTOGRAMS, compare, load
from VerifyCore import SAVED
from VerifyPaging import validate_answer

# Same order as ReportDynamic. Linear merges 30 CONT and SSM_CONV+SILU pairs.
COUNTS = [80, 30, 1, 162, 90, 40, 40, 160, 11, 2, 1589, 0]
OTHER = 10


def parse_graph(header, details):
    f = header.split('|')
    if len(f) != 26 or f[0] != 'DYNAMIC_GRAPH' or f[1] not in ('1', '2', '3', '4'):
        raise ValueError('图头格式或验证宽度无效')
    width = int(f[1])
    times = list(map(float, f[3::2]))
    if list(map(int, f[2::2])) != COUNTS:
        raise ValueError(f'{width} 行图的调度次数不符 {f[2::2]}')
    if any(not isfinite(t) or t < 0 or (t > 0) != bool(n) for t, n in zip(times, COUNTS)):
        raise ValueError('图计时异常')
    buckets = {}
    for line in details:
        p = line.split('|')
        if len(p) != 14 or p[0] != 'DYNAMIC_OP' or p[1] != f[1] or not all(p[2:6]):
            raise ValueError(f'算子格式或宽度错误 {line}')
        shape = tuple(map(int, p[6:10]))
        fused, n = map(int, p[10:12])
        us, wait = map(float, p[12:])
        key = (*p[2:6], shape)
        if key in buckets or n <= 0 or min(shape) <= 0 or fused != p[2].count('+'):
            raise ValueError(f'算子重复或调度、形状、融合数错误 {line}')
        if not (isfinite(us) and 0 <= wait <= us):
            raise ValueError(f'算子计时或等待时间错误 {line}')
        buckets[key] = (n, us, wait)
    if sum(n for n, _, _ in buckets.values()) != COUNTS[OTHER]:
        raise ValueError('明细调度数不等于图汇总')
    # Both the graph total and every bucket are rounded to 0.0001 us.
    if abs(sum(t for _, t, _ in buckets.values()) - times[OTHER]) > (1 + len(buckets)) * 0.0000501:
        raise ValueError('明细计时之和不等于图汇总')
    expected = ('CONT+SSM_CONV+SILU', 'conv_input', '-', 'f32', (width+3, 8192, 1, 1))
    if buckets.get(expected, (0,))[0] != 30:
        raise ValueError('卷积融合次数或形状不符')
    return width, times, buckets


def parse(lines, rows):
    starts = [i for i, line in enumerate(lines) if line.startswith('DYNAMIC_GRAPH|')]
    if not starts or starts[0] or len(starts) != sum(r['targetCalls'] for r in rows):
        raise ValueError('图数与回答记录不符，或首行不是图头')
    starts.append(len(lines))
    result = []
    pos = 0
    for q, row in enumerate(rows, 1):
        total = 0
        hist = Counter()
        for _ in range(row['targetCalls']):
            first, end = starts[pos:pos+2]
            try:
                graph = parse_graph(lines[first], lines[first+1:end])
            except ValueError as error:
                raise ValueError(f'第 {pos+1} 图，首行 {first+1}，{error}') from error
            width, times, _ = graph
            hist[width] += 1
            total += sum(times)
            if q > 1:
                result.append(graph)
            pos += 1
        if [hist[w] for w in range(1,5)] != row['verifiedBatches']:
            raise ValueError(f'第 {q} 题批宽与验证记录不符')
        if total > 1e6 * row['verifySeconds'] + 1:
            raise ValueError(f'第 {q} 题图计时超过验证计时')
    return result


def read(folder, task):
    rows = load(folder / (task + '.json'), False)
    ref = load(SAVED / 'linear-engine' / ('new-' + task + '.json'), False)
    compare(ref, rows)
    for expected, row in zip(ref, rows):
        if row['mode'] != 'dynamic' or row.get('draftBands') != 24 or validate_answer(row)['mode']:
            raise ValueError('应为 dynamic、24 词表段、关闭预取')
        if any(expected[k] != row[k] for k in HISTOGRAMS):
            raise ValueError('直方图与 Linear 基准不同')
    return parse((folder / (task + '.txt')).read_text().splitlines(), rows)


def report(graphs, title, top, detail):
    count = len(graphs)
    total = sum(sum(times) for _, times, _ in graphs)
    other = sum(times[OTHER] for _, times, _ in graphs)
    grouped = defaultdict(Counter)
    samples = defaultdict(lambda: [0.] * count)
    for i, (_, _, buckets) in enumerate(graphs):
        for (op, role, src, typ, shape), (n, t, wait) in buckets.items():
            label = op
            if detail:
                dims = 'x'.join(map(str, shape))
                label += f' {role} ← {src} {typ} {dims}'
            grouped[label].update(n=n, us=t, wait=wait)
            samples[label][i] += t
    sync = sum(x['wait'] for x in grouped.values())
    print(f'\n{title} 共 {count} 批。平均图 {total/count/1000:.3f} ms，其余 {other/count/1000:.3f} ms '
          f'({other/total:.1%})，其中等待 {sync/count/1000:.3f} ms ({sync/other:.1%})')
    print('每批 µs    等待 µs    中位 µs    最大 µs   次/批  其余占比  算子或融合链')
    for key, x in sorted(grouped.items(), key=lambda kv: -kv[1]['us'])[:top]:
        print(f"{x['us']/count:8.2f} {x['wait']/count:9.2f} {median(samples[key]):10.2f} "
              f"{max(samples[key]):10.2f} {x['n']/count:6.1f} {x['us']/other:8.1%}  {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--task', choices=['code','chat'])
    parser.add_argument('--top', default=10, type=int)
    args = parser.parse_args()
    if args.top < 1:
        parser.error('--top 必须为正整数')
    runs = {task: read(args.folder, task) for task in ([args.task] if args.task else ['code','chat'])}
    print('已检查全部图和输出 ID。排除算术对照。等待为线程 0 在外层同步内的耗时，'
          '已计入每批耗时，含负载不均和调度延迟。形状取融合链首个算子的输出。'
          '中位和最大按该组的每批总时间计算，未出现的形状在该批计零。')
    for task, graphs in runs.items():
        report(graphs, task, args.top, False)
        for w in sorted(set(g[0] for g in graphs)):
            report([g for g in graphs if g[0] == w], f'{task} {w} 行', args.top, True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f'采样校验失败，{error}')
