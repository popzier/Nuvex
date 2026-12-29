"""Check alternating strategies under one simulator binary and weight mapping path."""
from pathlib import Path
import re
import sys

from ReportPaging import SAVED, checked, summary, task_reference, check_answer
from VerifyAppMTP import read_samples, verify_rows
from VerifyRowKernels import app_rate

ORDER = ['off-code-warm', 'off-writing-warm', 'down-code-1', 'off-code-1',
         'off-writing-1', 'down-writing-1', 'down-writing-2', 'off-writing-2',
         'off-code-2', 'down-code-2']


def report(folder):
    if (folder/'order.txt').read_text().splitlines() != ORDER:
        raise ValueError('运行顺序与预热计划不一致')
    if not re.fullmatch('[0-9a-f]{64}', (folder/'installed.txt').read_text().strip()):
        raise ValueError('缺少已安装的版本标识')
    seen = set()
    total = count = 0
    print('| 题组 | 预取 | 第一轮 | 第二轮 | 合并输出 token/s | 验证调入次数 | 首词后调入次数 |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
    for task, label in [('code', '编程'), ('writing', '写作归纳')]:
        reference, routes = task_reference('code' if task == 'code' else 'chat')
        control = read_samples(SAVED/f'mapped-app/app-mtp-{task}-plain-1.json', True)
        for mode, name, turns in [('off', '预热', ['warm']), ('off', '关闭', [1, 2]), ('down', '实际路由', [1, 2])]:
            runs, links, events, after = [], [], [], []
            for turn in turns:
                path = folder / f'{mode}-{task}-{turn}.json'
                answers = verify_rows(path, control, True, seen, multi=True)
                for expected, answer, trace, sample in zip(reference, answers, routes, read_samples(path, True), strict=True):
                    n = check_answer(expected, sample)
                    u = answer['usage']
                    checked(answer, mode, trace)
                    # The standalone process stops at an accepted end marker.
                    # The App removes its cached row before the next question.
                    rollbacks = expected['rollbacks'].copy()
                    if expected['targetCalls'] + expected['accepted'] == n + 1:
                        if len(u['testTokenIDs']) != n + 1:
                            raise ValueError('命中的结束符没有记录')
                        rollbacks[0] += 1
                    if (u['testDraftBands'] != 24 or u['testRollbacks'] != rollbacks
                            or u['testDraftBatches'] != expected['verifiedBatches']
                            or u['mtpAccepted'] != expected['accepted']
                            or u['testPageins'] < u['testPaging']['pageins']):
                        raise ValueError(f'{path} 实际批次或页面事件异常')
                    if turn != 'warm':
                        count += 1
                        total += n
                long = answers[1:]
                uses = [r['usage'] for r in long]
                links.append(f'[{app_rate(uses):.2f}]({folder.name}/{path.name})')
                events.append(str(summary(long)['pageins']))
                after.append(str(sum(u['testPageins'] for u in uses)))
                runs.extend(uses)
            if len(links) < 2:
                links.append('—')
            print(f"| {label} | {name} | {' | '.join(links)} | {app_rate(runs):.2f} | "
                  f"{' / '.join(events)} | {' / '.join(after)} |")
    print(f'同一版本正式对照 {count} 条回答，{total} 个可见词元与独立基准一致。')


if __name__ == '__main__':
    report(Path(sys.argv[1]))
