"""Validate the simulator's A/B expert reruns and full-model timings."""
import argparse
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import re

from CompareMTP import HISTOGRAMS, compare, load
from TraceExpertRoutes import parse
from TraceVerification import report
from VerifyRowKernels import rate
from VerifySelection import SAVED, verify_runs


def replay(lines, rows, *, signs=False):
    n = 24
    length = n * 40 * rows * 8 * 2048
    mask = 3 if signs else {2: 7, 3: 687, 4: 2047}[rows]
    if len(lines) != 5 or lines[0] != f'verified {length} FP32 values per mode, dispatched gate/down mask {mask}':
        raise ValueError('未执行全部矩阵路径，或逐位核对数量不符')
    times = []
    for mode in range(2):
        parts = lines[1 + 2 * mode].split('|')
        if len(parts) != n + 4 or parts[:4] != ['MATRIX', str(rows), str(n), str(mode)]:
            raise ValueError('缺少交替测量，或模式和行数不一致')
        measured = list(map(float, parts[4:]))
        if any(not isfinite(t) or t <= 0 for t in measured):
            raise ValueError('计时值无效')
        # The first pass stores even batches for the control and odd for
        # the candidate. The second pass processes the opposite parity.
        ordered = [0] * n
        ordered[mode::2], ordered[1-mode::2] = measured[:n//2], measured[n//2:]
        times.append(ordered)
        summary = lines[2 + 2 * mode].split()
        if len(summary) != 13 or summary[:4] != [f'rows={rows}', 'n=24', 'mode=', str(mode)]:
            raise ValueError('回放汇总缺失')
        sorted_ms = sorted(measured)
        expected = [sorted_ms[6], median(measured), sorted_ms[18], sum(sorted_ms[6:18]) / 12]
        if (summary[4:12:2] != ['p25', 'median', 'p75', 'middle'] or summary[-1] != 'ms'
                or not all(isclose(a, float(b), abs_tol=0.000501)
                           for a, b in zip(expected, summary[5:12:2]))):
            raise ValueError('回放汇总与单批原始耗时不符')
    return length, *times


def routes(folder, task):
    root = SAVED / 'expert-routes'
    logged = load(root / f'{task}.json', False)
    reference = load(folder / f'all-{task}-1.json', False)
    compare(logged, reference)
    if any(a[k] != b[k] for a, b in zip(logged, reference) for k in HISTOGRAMS):
        raise ValueError('原始路由样本和正式测试的批次或命中分布不同')
    raw = (root / f'{task}.txt').read_text().splitlines()
    parse(raw, logged)
    # Keep route counts on the same long-answer workload as the speed table.
    raw = raw[40 * logged[0]['targetCalls']:]
    totals = Counter()
    batches = Counter()
    for i, line in enumerate(raw):
        ids = bytes.fromhex(line.split('|')[-1])
        if i % 40 == 0:
            batches[len(ids) // 8] += 1
        totals.update(Counter(ids).values())
    if sum(n * c for n, c in totals.items()) != 40 * 8 * sum(n * c for n, c in batches.items()):
        raise ValueError('路由的专家总数不符')
    return [batches[i] for i in range(1, 5)], [totals[i] for i in range(1, 5)]


def verify_replays(folder):
    total = 0
    print('| 回放题组 | 验证行数 | 旧版中位 ms | 新版中位 ms | 同批更快 |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for task, label, width in [('code', '编程', 2), ('code', '编程', 3), ('code', '编程', 4),
                               ('chat', '写作归纳', 2)]:
        path = folder / f'{task}-{width}.txt'
        n, old, new = replay(path.read_text().splitlines(), width)
        total += n
        wins = sum(a > b for a, b in zip(old, new))
        print(f'| [{label}]({folder.name}/{path.name}) | {width} | {median(old):.3f} | '
              f'{median(new):.3f} | {wins}/24 |')
    print(f'每版回放总计 {total:,} 个 FP32 输出。')


def check_operators(lines):
    expected = [('Ternary IQ1_S', 76400)]
    expected.extend((name, n) for n in [9792, 34272] for name in ['IQ1_S', 'IQ1_M'])
    expected.extend([('IQ2_XXS nb=2', 12864), ('IQ2_XXS nb=8', 3648),
                     ('IQ2_XS nb=2', 12864), ('IQ2_XS nb=3', 112), ('IQ2_XXS nb=3', 112)])
    expected.extend((f'{name} nb={nb} inputs={width}', width * (6288 if nb == 2 else 1680))
                    for nb in [2, 8, 3] for width in [3, 4] for name in ['IQ2_XXS', 'IQ2_XS'])
    if len(lines) != len(expected):
        raise ValueError('算子测试未完成')
    for line, (label, count) in zip(lines, expected):
        if not re.fullmatch(re.escape(label) + rf': {count} (outputs|results) match(ed)? b13721 .*bitwise[.,].*', line):
            raise ValueError(f'算子测试的名称、输出数或数值对照异常 {label}')
    return sum(count for _, count in expected)


def verify(folder, app):
    prior = SAVED / 'selection-engine'
    if ((folder / 'steps.txt').read_bytes() != (prior / 'steps.txt').read_bytes()
            or (folder / 'digest.txt').read_text().splitlines() != (prior / 'digests.txt').read_text().splitlines()[:1]):
        raise ValueError('长上下文的调用或输出摘要发生变化')
    checks = (folder / 'checks.txt').read_text().splitlines()
    print(f'算子回归核对 {check_operators(checks):,} 个输出。')
    for task in ['code', 'chat']:
        batches, slots = routes(folder, task)
        print(f'{task} 验证批数 {batches}，按输入数分组的专家调用数 {slots}。')
        samples = load(folder / f'all-{task}-1.json', False)
        for tag in ['control', 'q4']:
            rows = load(folder / f'scale/{tag}-{task}.json', False)
            compare(samples, rows)
            if any(a[k] != b[k] for a, b in zip(rows, samples)
                   for k in (*HISTOGRAMS, 'mode', 'draftBands')):
                raise ValueError('缩放对照的预测统计不一致')
            print(f'{task} {tag} {rate(rows[1:]):.2f} token/s')
    verify_replays(folder)
    verify_runs(folder, app)
    original = load(folder / 'trace.json', False)
    repeat = load(folder / 'repeat.json', False)
    compare(original, repeat)
    if any(a[k] != b[k] for a, b in zip(original, repeat)
           for k in (*HISTOGRAMS, 'mode', 'draftBands', 'targetCalls')):
        raise ValueError('复测的固定三候选路径发生变化')
    print('复测同一份四行验证程序')
    report(folder / 'repeat.txt', rows=4, selection=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('engine', type=Path)
    parser.add_argument('app', type=Path, nargs='?')
    args = parser.parse_args()
    verify(args.engine, args.app)
