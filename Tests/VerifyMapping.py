"""Pair individual synthetic scans by the original randomized round."""
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import sys

MODES = ['fresh', 'advise4', 'touch4', 'alias4', 'miss4', 'advise8', 'touch8', 'alias8']


def report(path):
    scans = {}
    with path.open() as stream:
        for raw in csv.DictReader(stream):
            mode = raw.pop('mode')
            index = int(raw.pop('round'))
            key = (mode, index)
            if key in scans or mode not in MODES or index not in range(12):
                raise ValueError('小文件测试有额外或重复样本')
            row = {k: float(v) if k.endswith('_us') else int(v) for k, v in raw.items()}
            if any(v < 0 or not isfinite(v) for v in row.values()) or not row['checksum']:
                raise ValueError('小文件测试计数或时间无效')
            if ((mode == 'fresh') != (row['prepared'] == 0) or
                    row['scan_us'] == 0 or row['hot_us'] == 0):
                raise ValueError('小文件测试扫描或预取次数不符')
            row['total_us'] = row['prep_us'] + row['scan_us']
            scans[key] = row
    if len(scans) != len(MODES)*12 or any(
            len({scans[mode, i]['checksum'] for mode in MODES}) != 1 for i in range(12)):
        raise ValueError('缺少配对轮次或同一轮扫描校验和不一致')
    events = sum(r[k] for r in scans.values() for k in ['prep_in', 'scan_in', 'hot_in'])
    print(f"共 {len(scans)} 次测试，驻留页数 {sorted({v['resident'] for v in scans.values()})}，"
          f"页面调入 {events} 次，写时复制 {sum(r['cow'] for r in scans.values())} 次。")
    print('| 配置 | 预取缺页 | 首读缺页 | 预取 μs | 首读 μs | 合计 μs | 较快轮次 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for mode in MODES:
        paired = [scans[mode, i] for i in range(12)]
        wins = sum(r['total_us'] < scans['fresh', i]['total_us'] for i, r in enumerate(paired))
        cells = [median(q[k] for q in paired) for k in
                 ('prep_faults', 'scan_faults', 'prep_us', 'scan_us', 'total_us')]
        print(f'| {mode} | ' + ' | '.join(f'{x:.2f}' for x in cells) + f' | {wins}/12 |')


if __name__ == '__main__':
    report(Path(sys.argv[1]))
