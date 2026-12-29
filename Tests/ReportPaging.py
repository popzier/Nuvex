"""Cross-check every answer against greedy IDs and the independent routing trace."""
import argparse
import json
from pathlib import Path

from CompareAnswers import read_samples
from CompareMTP import compare, load, HISTOGRAMS
from TraceExpertRoutes import parse
from VerifyCore import SAVED
from VerifyPaging import MODES, summarize, validate_answer
from VerifyRowKernels import rate, verify_apps
from VerifyTeam import check_answer

LABEL = {'code': '编程', 'chat': '写作归纳', 'off': '关闭', 'hint': '提前预测',
         'down': '实际路由', 'rank': '仅排序', 'touch': '主动触页', 'auto': '自动'}
ORDER = [f'{mode}-{task}-{turn}' for task, turn, modes in [
    ('code', 1, ['off', 'hint', 'down']), ('chat', 1, ['down', 'hint', 'off']),
    ('chat', 2, ['off', 'hint', 'down']), ('code', 2, ['down', 'hint', 'off']),
    ('code', 'other', ['rank', 'touch', 'auto']), ('chat', 'other', ['auto', 'touch', 'rank'])]
    for mode in modes]


def checked(row, mode, trace):
    # The first dimension in both histograms counts one-row calls, including
    # final checks without a proposal. All counts are per answer.
    stats = validate_answer(row)
    raw = row['usage']['testPaging'] if 'usage' in row else row['paging']
    if stats['mode'] != MODES.index(mode):
        raise ValueError('请求与实际运行的预取模式不同')
    for k in ('activeRows', 'drainedUS', 'completed'):
        if type(raw.get(k)) is not int or raw[k] < 0:
            raise ValueError(f'预取计数无效 {k}')
    if raw['completed'] > stats['ready'] or (mode == 'down' and stats['issued'] < 8 * raw['completed']):
        raise ValueError('提前完成的任务数与发出请求或排序完成数不符')
    if mode in ('rank', 'off') and raw['completed']:
        raise ValueError('未发出页面提示的模式记录了完成事件')
    if stats['graphs'] != len(trace):
        raise ValueError('主模型验证批次和路由记录数不符')
    if not stats['active']:
        if raw['activeRows'] or raw['drainedUS'] or raw['completed']:
            raise ValueError('未激活预取时出现异步任务')
        return
    widths = row['usage']['testDraftBatches'] if 'usage' in row else row['verifiedBatches']
    sizes = [k for k, count in enumerate(widths, 1) for _ in range(count)]
    if not sum(sizes[:stats['active']]) <= raw['activeRows'] <= sum(sizes[-stats['active']:]):
        raise ValueError('预取有效行数越界')
    if mode != 'auto' and raw['activeRows'] != stats['positions']:
        raise ValueError('未覆盖全部有效行')
    if mode != 'down' and stats['proposed'] != 2 * 39 * raw['activeRows']:
        raise ValueError('候选数与跨层预取预算不符')
    if mode != 'auto' or stats['active'] == stats['graphs']:
        start = 0 if mode == 'down' else 1
        unique = sum(len(ids) for batch in trace for ids in batch[start:])
        if stats['unique'] != unique:
            raise ValueError('逐层去重的真实专家需求与独立路由记录不符')


def task_reference(task):
    folder = SAVED / 'expert-routes'
    reference = load(folder / f'{task}.json', False)
    baseline = 'sim-state-code-baseline' if task == 'code' else 'sim-dflash-256-baseline'
    compare(load(SAVED / (baseline + '.json'), True), reference)
    _, trace = parse((folder/f'{task}.txt').read_text().splitlines(), reference)
    return reference, trace


def read_run(path, mode, reference, trace):
    rows = load(path, False)
    compare(reference, rows)
    for expected, row, batches in zip(reference, rows, trace):
        if row['mode'] != 'dynamic' or row.get('draftBands') != 24 or any(
                row[k] != expected[k] for k in HISTOGRAMS):
            raise ValueError(f'{path} 草稿或验证批次不符')
        checked(row, mode, batches)
    return rows[1:]


def summary(rows):
    result = summarize(rows)
    extra = [r['usage']['testPaging'] if 'usage' in r else r['paging'] for r in rows]
    return {**result, **{k: sum(x[k] for x in extra) for k in ['completed', 'drainedUS']}}


def report(folder):
    if (folder / 'order.txt').read_text().splitlines() != ORDER:
        raise ValueError('测试次序与预定顺序不同')
    print('| 题组 | 预取 | 第一轮 | 第二轮 | 合并输出 token/s | 验证 ms/批 | 第一轮调入 | 第二轮调入 |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    data = []
    for task in ['code', 'chat']:
        reference, trace = task_reference(task)
        for mode in ['off', 'hint', 'down', 'rank', 'touch', 'auto']:
            runs = []
            links = []
            for turn in ([1, 2] if mode in ('off', 'hint', 'down') else ['other']):
                path = folder / f'{mode}-{task}-{turn}.json'
                rows = read_run(path, mode, reference, trace)
                runs.append(rows)
                links.append(f'[{rate(rows):.2f}]({folder.name}/{path.name})')
            all_rows = sum(runs, [])
            events = [f"{summary(run)['pageins']:,}" for run in runs]
            if len(runs) == 1:
                links.append('—')
                events.append('—')
            s = summary(all_rows)
            verify = 1000 * sum(r['verifySeconds'] for r in all_rows) / s['graphs']
            print(f"| {LABEL[task]} | {LABEL[mode]} | {' | '.join(links)} | {rate(all_rows):.2f} | "
                  f"{verify:.2f} | {' | '.join(events)} |")
            if mode != 'off':
                data.append((task, mode, s))
    telemetry(data)


def telemetry(data):
    print('| 题组 | 预取 | 激活批次 | 真实需求 | 预测命中 | 提示或触页命中 | 按时完成层数 | 累计页次 | 等待队列 ms |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for task, mode, s in data:
        prediction = f"{s['hits']:,}/{s['proposed']:,}" if s['proposed'] and mode != 'down' else '—'
        hits = f"{s['useful']:,}/{s['issued']:,}" if s['issued'] else '—'
        done = f"{s['completed']:,}/{s['jobs']:,}" if s['jobs'] and mode != 'rank' else '—'
        print(f"| {LABEL[task]} | {LABEL[mode]} | {s['active']}/{s['graphs']} | {s['unique']:,} | "
              f"{prediction} | {hits} | {done} | {s['pages']:,} | {s['drainedUS']/1000:.3f} |")


def app_report(app):
    print(verify_apps(app, dynamic=True, multi=True, both=True))
    if read_samples(app / 'warm.json', True) != read_samples(SAVED/'mapped-app/app-mtp-code-plain-1.json', True):
        raise ValueError('预热贪心 ID 不符')
    versions = [v.split()[-1] for v in (app/'versions.txt').read_text().splitlines()[:2]]
    installed = (app/'installed.txt').read_text().strip()
    if installed not in versions:
        raise ValueError('保留的模拟器版本未知')
    print('| 题组 | 预取 | 轮次 | 验证阶段缺页 | 验证阶段调入 | 首词后调入 | 中间更新 |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
    data = []
    count = tokens = 0
    for task, suite in [('code', 'code'), ('chat', 'writing')]:
        reference, trace = task_reference(task)
        for mode, build in [('off', 'prior'), ('down', 'rows')]:
            runs = []
            for turn in [1, 2]:
                path = app/f'{build}-{suite}-{turn}.json'
                records = json.loads(path.read_text())
                for expected, row, batches, sample in zip(reference, records, trace, read_samples(path, True)):
                    tokens += check_answer(expected, sample)
                    count += 1
                    checked(row, mode, batches)
                long = records[1:]
                s = summary(long)
                for r in long:
                    u = r['usage']
                    if u['testPageins'] < u['testPaging']['pageins'] or u['testFaults'] < u['testPaging']['faults']:
                        raise ValueError('验证图事件超出整题事件')
                    if not 0 < u['testPreviewUpdates'] <= 2 + int(u['totalSeconds'] / 0.05):
                        raise ValueError('界面刷新次数与合并模式不符')
                full = sum(r['usage']['testPageins'] for r in long)
                frames = sum(r['usage']['testPreviewUpdates'] for r in long)
                print(f"| {LABEL[task]} | {LABEL[mode]} | {turn} | {s['faults']:,} | {s['pageins']:,} | "
                      f"{full:,} | {frames} |")
                runs.extend(long)
            if mode == 'down':
                data.append((task, mode, summary(runs)))
    telemetry(data)
    print(f'App 正式测试 {count} 条回答，{tokens} 个可见词元均与独立基准一致。')
    print('保留模拟器版本为' + ('实际路由预取' if installed == versions[1] else '关闭预取'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('engine', type=Path)
    parser.add_argument('app', type=Path, nargs='?')
    args = parser.parse_args()
    report(args.engine)
    if args.app:
        app_report(args.app)
