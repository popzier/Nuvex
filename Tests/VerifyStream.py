"""Check the projection replay separately from measured, end-to-end throughput."""
from statistics import median
from pathlib import Path
from math import isfinite
import sys

from CompareAnswers import read_samples
from CompareMTP import compare, load
from VerifyRowKernels import verify_target
from VerifyTeam import verify_pairs

SAVED = Path(__file__).resolve().parents[1] / 'Docs/Measurements'
COUNTS = {'q4_K_256x8192': 80, 'q4_K_2048x12288': 30, 'q4_K_4096x2048': 30,
          'q4_K_2048x248320': 1, 'q5_K_2048x512': 100, 'q5_K_512x2048': 40,
          'q5_K_2048x8192': 10, 'q5_K_4096x2048': 10, 'q8_0_8192x260': 80,
          'q8_0_2048x64': 30, 'q8_0_8192x256': 1, 'q8_0_256x8192': 1, 'full': 413}
SHARED = {'q4_K_2048x12288', 'q4_K_4096x2048', 'q4_K_2048x248320',
          'q5_K_2048x8192', 'q5_K_4096x2048', 'q8_0_8192x260'}


def matrices(lines):
    if not lines or lines[0] != 'model 413 matrices 1410285568 bytes':
        raise ValueError('模型矩阵的数量或字节总数有误')
    data = {}
    for row in lines[1:]:
        parts = row.split()
        if len(parts) != 37 or parts[:13:2] != ['shape', 'rows', 'count', 'values', 'mode', 'shared', 'ms']:
            raise ValueError('每行须包含 24 轮交替测量')
        key = parts[1]
        rows, count, values, mode, shared = map(int, parts[3:13:2])
        if rows not in (2, 3, 4) or mode not in (0, 1) or COUNTS.get(key) != count:
            raise ValueError('矩阵形状或模式不符')
        expected = count if key in SHARED or (rows == 3 and key == 'q5_K_2048x512') else 0
        outputs = count * int(key.split('x')[-1]) if key != 'full' else 1600448
        if key == 'full':
            expected = 261 if rows == 3 else 161
        if values != outputs * rows or shared != mode * expected:
            raise ValueError('实际输出数或共享打包计数不符')
        samples = list(map(float, parts[13:]))
        label = (key, rows, mode)
        if label in data or not all(isfinite(x) and x > 0 for x in samples):
            raise ValueError('计时记录重复或无效')
        data[label] = samples
    if len(data) != len(COUNTS) * 6:
        raise ValueError('缺少计时记录')
    return data


def report(path):
    data = matrices(path.read_text().splitlines())
    totals = {}
    print(path.name)
    for rows in (2, 3, 4):
        base, new = (data['full', rows, mode] for mode in (0, 1))
        wins = sum(a > b for a, b in zip(base, new))
        totals[rows] = median(new)
        print(f'{rows} 行，旧版 {median(base):.3f} ms，新版 {median(new):.3f} ms，'
              f'新版用时较短 {wins}/24')
    return totals


def estimate(folder, times, task):
    # No projection graph replay for single-token fallback. Leave its cost
    # out of this estimate, but count it in the full verification budget.
    rows = [row for turn in (1, 2)
            for row in load(folder / f'all-{task}-{turn}.json', False)[1:]]
    calls = sum(row['targetCalls'] for row in rows)
    intervals = sum(len(row['tokens']) - 1 for row in rows)
    draft = sum(row['draftSeconds'] for row in rows)
    verify = sum(row['verifySeconds'] for row in rows)
    histogram = [sum(row['verifiedBatches'][k] for row in rows) for k in range(4)]
    if sum(histogram) != calls:
        raise ValueError('批次数不符')
    packed = sum(times[k] * histogram[k - 1] for k in times)
    print(f'{task} 两轮含 {intervals} 个输出间隔，验证批次 {histogram}，草稿 {draft:.3f} 秒。'
          f'实际验证 {1000 * verify / calls:.2f} ms/批，'
          f'200 token/s 可用 {(intervals / 200 - draft) * 1000 / calls:.2f} ms/批，'
          f'按回放中位数加权估算量化投影 {packed / calls:.2f} ms/批。')


def verify(folder, app=None):
    times = report(folder / 'dense.txt')
    print(verify_target(folder, multi=True))
    reference = load(SAVED / 'sim-dflash-64-baseline.json', True)
    for tag in ('base', 'all'):
        compare(reference, load(folder / f'{tag}-chat-warm.json', False))
    for task in ('code', 'chat'):
        estimate(folder, times, task)
    if app:
        verify_pairs(folder, app)
        if (app / 'restored.txt').exists():
            original = (app / 'versions.txt').read_text().splitlines()[0].split()[-1]
            if (app / 'restored.txt').read_text().strip() != original:
                raise ValueError('复原版本与旧版不一致')
        if (app / 'warm.json').exists():
            warm = read_samples(app / 'warm.json', True)
            if warm != read_samples(SAVED / 'mapped-app/app-mtp-code-plain-1.json', True):
                raise ValueError('App 预热输出与基准不同')


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        sys.exit('用法  python3 -B Tests/VerifyStream.py 引擎记录目录 [App 记录目录]')
    verify(*map(Path, sys.argv[1:]))
