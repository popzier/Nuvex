"""Verify graph transitions, paired output digests, answers and throughput."""
import argparse
from pathlib import Path
import re

from CheckSelection import check_masks
from CompareAnswers import read_samples
from CompareMTP import compare, load
from TraceVerification import report
from VerifyCore import SAVED
from VerifyRowKernels import verify_target
from VerifyTeam import verify_pairs


def validate(steps, graph, digests, experts):
    # Mirror QSABoundary.cpp. Align the CPU pool capacity, including its
    # extra sentinel cell, before testing the all-pools shortcut.
    widths = [8, 9, 15] + [32] * 62 + [28, 2, 4, 1, 4, 32, 8, 9, 8, 9, 4]
    if len(graph) != len(widths):
        raise ValueError('缺少或重复计算图')
    position = outputs = shared = fused = 0
    expected_steps = []
    for i, (n, line) in enumerate(zip(widths, graph), 1):
        if i == 69:
            position -= 3
            expected_steps.append('rollback 2050 to 2047')
        if i == 74:
            position = 0
        position += n
        count = n if n <= 4 else 1
        outputs += count
        expected_steps.append(f'step {i} end {position} rows {n} outputs {count}')
        pools = (position // 4 // 64 + 1) * 64
        queries = 1 if pools <= 512 else 10
        joins = 40 if n <= 8 else 0
        shared += int(queries == 1)
        fused += int(joins > 0)
        counts = [n, pools, queries, 10, 20, queries, queries, 10, joins, joins]
        if line != 'SELECTION|' + '|'.join(map(str, counts)):
            raise ValueError(f'第 {i} 张计算图中索引、缓存、注意力或专家计数不符')
    logits = outputs * 248320
    expected_steps.append(f'checked {len(widths)} batches {outputs} outputs {logits} logits')
    if steps != expected_steps:
        raise ValueError('输入批次、回滚、清空或输出数不符')
    if len(digests) != 2 or not re.fullmatch('[0-9a-f]{64}', digests[0]) or digests[0] != digests[1]:
        raise ValueError('对照组和实验组的词表分数摘要缺失或不同')
    if experts != [
        '221184 shared expert outputs matched b13721 MUL + ADD bitwise',
        '442368 weighted MoE outputs matched b13721 MUL + CUSTOM bitwise, 1/3/8 threads, 1..8 tokens, compact and padded',
    ]:
        raise ValueError('专家数值检查不完整')
    return len(widths), shared, fused, logits


def boundary(folder):
    names = ['steps', 'selection', 'digests', 'experts']
    total, shared, fused, logits = validate(*[(folder / (n + '.txt')).read_text().splitlines() for n in names])
    print(f'{total} 批中 {shared} 批共享索引，{total - shared} 批分层索引，'
          f'{fused} 批启用两处专家合并。{logits:,} 个词表分数的完整摘要一致。')
    check_masks()


def budget(folder):
    for task, label in [('code', '编程'), ('chat', '写作归纳')]:
        rows = [r for turn in (1, 2)
                for r in load(folder / f'all-{task}-{turn}.json', False)[1:]]
        intervals = sum(len(row['tokens']) - 1 for row in rows)
        batches = sum(row['targetCalls'] for row in rows)
        draft = sum(row['draftSeconds'] for row in rows)
        target = sum(row['verifySeconds'] for row in rows)
        # Leave non-model overhead out to get an optimistic time allowance.
        left = (intervals / 200 - draft) / batches
        print(f'{label}共 {intervals} 个解码间隔，{batches} 批验证，草稿耗时 {draft:.3f} 秒。'
              f'每批实际验证 {1000 * target / batches:.2f} ms，'
              f'200 token/s 可用 {1000 * left:.2f} ms，'
              f'省去所有草稿时间后按当前命中可达 {intervals / target:.2f} token/s。')


def verify(folder, app):
    boundary(folder)
    verify_runs(folder, app)


def verify_runs(folder, app):
    """Compare two dynamic MTP runners and the separate four-row CPU profile."""
    print(verify_target(folder, multi=True))
    reference = load(SAVED / 'sim-dflash-64-baseline.json', True)
    for name in ('all', 'base'):
        compare(reference, load(folder / f'{name}-chat-warm.json', False))
    budget(folder)
    samples = load(folder / 'trace.json', False)
    compare(load(SAVED / 'sim-state-code-baseline.json', True), samples)
    if any(r['mode'] != 'mtp3' or r['draftBands'] != 24 for r in samples):
        raise ValueError('计时图未使用三候选与 24 个草稿区间')
    report(folder / 'trace.txt', rows=4, selection=True)
    if app:
        verify_pairs(folder, app)
        warm = read_samples(app / 'warm.json', True)
        if warm != read_samples(SAVED / 'mapped-app/app-mtp-code-plain-1.json', True):
            raise ValueError('App 预热回答不符')
        versions = (app / 'versions.txt').read_text().splitlines()
        version = (app / 'installed.txt').read_text().strip()
        if version not in [line.split()[-1] for line in versions[:2]]:
            raise ValueError('安装版的摘要与两次测试均不符')
        print('模拟器保留了' + ('新版' if version == versions[1].split()[-1] else '上一版'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--boundary', action='store_true', help='仅核对跨预算测试和专家合并')
    parser.add_argument('engine', type=Path)
    parser.add_argument('app', type=Path, nargs='?')
    args = parser.parse_args()
    if args.boundary:
        boundary(args.engine)
    else:
        verify(args.engine, args.app)
