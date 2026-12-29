"""Check the two UI scheduling builds, including memory events and all IDs."""
import argparse
import json
from pathlib import Path

from CompareAnswers import read_samples
from VerifyCore import SAVED
from VerifyRowKernels import app_rate
from VerifyTeam import verify_pairs


def counters(usage, paced):
    values = [usage.get(k) for k in ['testPreviewUpdates', 'testFaults', 'testPageins']]
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError('缺少有效的刷新次数或进程事件计数')
    updates, faults, pageins = values
    if updates > usage['output'] or (usage['output'] > 1 and updates == 0):
        raise ValueError('中间文本更新次数与可见词元数不符')
    # The first complete prefix is immediate. The remaining commits have
    # 50 ms spacing. Use the whole request duration, allowing for the
    # final handoff between returning from the actor and closing the buffer.
    if paced and updates > 2 + int(usage['totalSeconds'] / 0.05):
        raise ValueError('合并版的中间更新次数超过定时上限')
    return updates, faults, pageins


def verify(folder):
    verify_pairs(SAVED / 'matrix-engine', folder)
    if read_samples(folder / 'warm.json', True) != read_samples(
            SAVED / 'mapped-app/app-mtp-code-plain-1.json', True):
        raise ValueError('预热内容与贪心基准不符')
    print('| 题组 | 刷新方式 | 轮次 | 可见词元 | 中间更新 | 缺页 | 页面调入 | 输出 token/s |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    answers = {}
    for task, name in [('code', '编程'), ('writing', '写作归纳')]:
        for version, label in [('prior', '逐次'), ('rows', '合并')]:
            for turn in [1, 2]:
                path = folder / f'{version}-{task}-{turn}.json'
                rows = [row['usage'] for row in json.loads(path.read_text())]
                tally = [counters(row, version == 'rows') for row in rows]
                if len(rows) != 3 or rows[0]['output'] != 1:
                    raise ValueError('预期一道单词元算术题和两道长答')
                answers[task, version, turn] = rows[1:]
                updates, faults, pageins = map(sum, zip(*tally[1:]))
                n = sum(r['output'] for r in rows[1:])
                print(f'| {name} | {label} | [{turn}]({folder.name}/{path.name}) | {n} | '
                      f'{updates} | {faults:,} | {pageins:,} | {app_rate(rows[1:]):.2f} |')
    for version in ('prior', 'rows'):
        all_rows = [row for (_, build, _), rows in answers.items() if build == version for row in rows]
        print(f'{version} 可见输出 {sum(r["output"] for r in all_rows)}，'
              f'中间更新 {sum(r["testPreviewUpdates"] for r in all_rows)}，'
              f'合并速度 {app_rate(all_rows):.2f} token/s。')
    pairs = [(a, b) for (task, version, turn), rows in answers.items() if version == 'prior'
             for a, b in zip(rows, answers[task, 'rows', turn])]
    different = [(a, b) for a, b in pairs if a['testPageins'] != b['testPageins']]
    same_direction = sum((a['testPageins'] - b['testPageins']) *
                         (a['decodeSeconds'] - b['decodeSeconds']) > 0 for a, b in different)
    print(f'{len(pairs)} 对长答中，{len(different)} 对页面调入次数不同，'
          f'其中 {same_direction} 对调入更多的版本解码用时更长。')
    installed = (folder / 'installed.txt').read_text().strip()
    builds = [line.split()[-1] for line in (folder / 'versions.txt').read_text().splitlines()[:2]]
    if installed not in builds:
        raise ValueError('实际安装版本与两份构建都不匹配')
    print('保留的模拟器 App 使用' + ('合并更新。' if installed == builds[1] else '逐次更新。'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('app', type=Path)
    verify(parser.parse_args().app)
