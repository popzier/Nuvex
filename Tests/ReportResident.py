"""One model mapping per suite, one fresh set of contexts per answer."""
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from ReportLinear import HISTOGRAMS, LABEL, SAVED, VARIANT, compare, load, off, rate

ORDER = ('warm','base1','lift1','new1','new2','lift2','base2')


def trace(rows, mode, events):
    result = Counter()
    for r in rows:
        hist = Counter()
        for _ in range(r['targetCalls']):
            fields = next(events, '').split('|')
            if len(fields) != 6 or fields[0] != 'LINEAR':
                raise ValueError('缺少主模型调度记录')
            policy, width, seen, fast, conv = map(int, fields[1:])
            if (policy != mode or not 1 <= width <= 4 or seen != 413 or
                    fast != (140 if width > 1 and mode else 0) or conv != (30 if mode else 0)):
                raise ValueError(f'实际内核执行次数不符 {fields}')
            hist[width] += 1
            result['fast'] += fast
            result['conv'] += conv
            result['total'] += 30 if mode else 0
        if [hist[i] for i in range(1,5)] != r['verifiedBatches']:
            raise ValueError('主图行数与草稿对不上')
    return result


def verify(folder, task):
    lines = [json.loads(s) for s in (folder/f'{task}.jsonl').read_text().splitlines()]
    events = iter((folder/f'{task}.txt').read_text().splitlines())
    if [line['name'] for line in lines] != list(ORDER):
        raise ValueError('单次加载的对照顺序不符')
    runs = {}
    counts = Counter()
    with TemporaryDirectory() as tmp:
        for line in lines:
            label, data = line['name'], line['rows']
            tmpfile = Path(tmp)/'rows.json'
            tmpfile.write_text(json.dumps(data))
            rows = load(tmpfile, False)
            tag = 'base' if label == 'warm' else label[:-1]
            ref = load(SAVED/f'linear-engine/{tag}-{task}.json', False)
            compare(ref, rows)
            for row, expected in zip(rows, ref, strict=True):
                off(row)
                if (row['mode'] != 'dynamic' or row['draftBands'] != 24 or
                        any(row[k] != expected[k] for k in HISTOGRAMS)):
                    raise ValueError('单次加载的回答与独立运行的验证方式不符')
            counts += trace(rows, 3 if tag == 'new' else 0, events)
            runs[label] = rows[1:]
    if next(events, None) is not None:
        raise ValueError('存在重复或额外的调度记录')
    return runs, counts


def budget(rows):
    # The decode clock ends at the last visible token. Include work through
    # EOS here so that the allowed cost is conservative for short answers.
    intervals = sum(len(row['tokens']) - 1 for row in rows)
    batches = sum(row['targetCalls'] for row in rows)
    draft = sum(row['draftSeconds'] for row in rows)
    verify = sum(row['verifySeconds'] for row in rows)
    allowed = intervals / 200 - draft
    return (intervals, batches, intervals / batches, draft,
            1000 * verify / batches, 1000 * allowed / batches)


def report(folder):
    print('| 题组 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 验证 ms/批 | 两轮调入 |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
    checks, estimates = [], []
    for task in ['code','chat']:
        runs, counts = verify(folder, task)
        for tag in ('base','lift','new'):
            a,b = [runs[tag+str(i)] for i in (1,2)]
            v = 1000*sum(x['verifySeconds'] for x in a+b)/sum(x['targetCalls'] for x in a+b)
            pageins = [sum(off(r)['pageins'] for r in group) for group in [a,b]]
            print(f'| {LABEL[task]} | {VARIANT[tag]} | {rate(a):.2f} | {rate(b):.2f} | '
                  f'{rate(a+b):.2f} | {v:.2f} | {pageins[0]} / {pageins[1]} |')
        checks.append(f"{LABEL[task]} 优化投影调度 {counts['fast']} 次，"
                      f"转置卷积合并 {counts['conv']}/{counts['total']} 次，包含算术题。")
        n, batches, avg, draft, current, allowed = budget(runs['new1'] + runs['new2'])
        estimates.append(f'| {LABEL[task]} | {n} | {batches} | {avg:.2f} | {draft:.3f} | '
                         f'{current:.2f} | {allowed:.2f} |')
    print(*checks, sep='\n')
    print('| 题组 | 可见输出间隔 | 验证批次 | 间隔/批 | 草稿 s | 当前 ms/批 | 目标预算 ms/批 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    print(*estimates, sep='\n')


if __name__ == '__main__':
    report(Path(sys.argv[1]))
