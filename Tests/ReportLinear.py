"""Check the projection replays and compare the tested policy with its real controls."""
from pathlib import Path
from math import isfinite
from statistics import median
import argparse
import json

from CompareMTP import HISTOGRAMS, compare, load
from CompareAnswers import read_samples
from ReportPaging import SAVED
from VerifyTeam import check_answer
from VerifyPaging import validate_answer
from VerifyStream import COUNTS
from VerifyRowKernels import rate, verify_apps

BASE = {'chat': 'sim-dflash-256-baseline', 'code': 'sim-state-code-baseline',
        'mixed': 'core-gaps/mixed-baseline-1', 'languages': 'draft-app/lang-base'}
LABEL = {'chat': '写作归纳', 'code': '编程', 'mixed': '中英混合', 'languages': '日语与阿语'}
VARIANT = {'base': '原版', 'lift': '仅分差规则', 'new': '规则与内核'}
ORDER = ['lift-chat', 'lift-code', 'base-code', 'base-chat', 'new-chat', 'new-code']
HELD = ['base-mixed', 'new-mixed', 'new-languages', 'base-languages']
Q4 = {'q4_K_2048x12288', 'q4_K_4096x2048'}
Q8 = 'q8_0_8192x260'


def expected(key, family, mode):
    if family != 'projection':
        return 0 if not mode else 61 if key == 'full' else (
            COUNTS[key] if key in Q4 or key == 'q4_K_2048x248320' else 0)
    q4 = 60 if key == 'full' else COUNTS[key] if key in Q4 else 0
    q8 = 80 if key in ('full', Q8) else 0
    return (q4 if mode & 1 else 0) + (q8 if mode & 2 else 0)


def parse(lines, family):
    if not lines or lines[0] != 'model 413 matrices 1410285568 bytes':
        raise ValueError('投影回放的矩阵数或权重字节数不符')
    rounds = {'tiles': 16, 'chunks': 24, 'projection': 24}[family]
    results = {}
    for line in lines[1:]:
        f = line.split()
        if len(f) != 13 + rounds or f[:13:2] != ['shape','rows','count','values','mode','shared','ms']:
            raise ValueError('字段或样本数不符')
        k = f[1]
        rows, count, values, mode, active = map(int, f[3:13:2])
        label = k, rows, mode
        if k not in COUNTS or count != COUNTS[k] or rows not in range(2,5) or mode not in range(4) or label in results:
            raise ValueError('矩阵不符或样本重复')
        outputs = 1600448 if k == 'full' else int(k.split('x')[-1]) * count
        if active != expected(k, family, mode) or values != rows * outputs:
            raise ValueError('实际执行内核或输出数不符')
        results[label] = list(map(float, f[13:]))
        if not all(isfinite(t) and t > 0 for t in results[label]):
            raise ValueError('投影计时无效')
    if len(results) != len(COUNTS) * 12:
        raise ValueError('缺少投影对照')
    return results


def matrices(folder):
    print('| 回放 | 行 | 原版 ms | 方案一 ms | 方案二 ms | 方案三 ms | 三种方案较快轮次 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | --- |')
    for family in ['tiles', 'chunks', 'projection']:
        stats = parse((folder/(family+'.txt')).read_text().splitlines(), family)
        for w in [2,3,4]:
            groups = [stats['full', w, i] for i in range(4)]
            cells = [f'{median(x):.3f}' for x in groups]
            wins = [str(sum(x < y for x,y in zip(g, groups[0]))) for g in groups[1:]]
            print(f"| [{family}]({folder.name}/{family}.txt) | {w} | {' | '.join(cells)} | {' / '.join(wins)} |")


def off(row):
    p = validate_answer(row)
    if p['mode'] or p['active'] or p['pages']:
        raise ValueError('对照实验中误启用了预取')
    return p


def run(path, suite, tag):
    rows = load(path, False)
    ref = load(SAVED/(BASE[suite]+'.json'), True)
    if len(rows) != len(ref) or len(rows) != 3:
        raise ValueError('回答数量与基准不符')
    compare(ref, rows)
    for row in rows:
        if row['mode'] != 'dynamic' or row['draftBands'] != 24:
            raise ValueError('草稿深度或词表配置不符')
        off(row)
    if suite in ['chat','code']:
        if tag == 'base':
            control = load(SAVED/'expert-routes'/f'{suite}.json', False)
        elif tag == 'new':
            control = load(path.parent/f'lift-{suite}.json', False)
        else:
            control = None
        if control:
            for x,y in zip(rows, control, strict=True):
                if any(x[k] != y[k] for k in HISTOGRAMS):
                    raise ValueError('相同预测策略的验证批次或命中数变化')
    return rows


def engine(folder, held=False):
    if (folder/'order.txt').read_text().splitlines() != (HELD if held else ORDER):
        raise ValueError('引擎测试顺序不符')
    print('| 任务 | 版本 | 主批 | 草稿命中 | 1 / 2 / 3 / 4 行 | 草稿 s | 验证 ms/批 | 调入 | 输出 token/s |')
    print('| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |')
    link = ('linear-engine/held' if held else folder.name)
    for suite in (['mixed','languages'] if held else ['code','chat']):
        for tag in (['base','new'] if held else ['base','lift','new']):
            path = folder/f'{tag}-{suite}.json'
            rows = run(path, suite, tag)[1:]
            def total(k):
                return sum(r[k] for r in rows)
            batches = total('targetCalls')
            counts = ' / '.join(str(sum(r['verifiedBatches'][i] for r in rows)) for i in range(4))
            reads = sum(off(r)['pageins'] for r in rows)
            print(f"| {LABEL[suite]} | [{VARIANT[tag]}]({link}/{path.name}) | {batches} | "
                  f"{total('accepted')}/{total('draftCalls')} | {counts} | {total('draftSeconds'):.3f} | "
                  f"{1000*total('verifySeconds')/batches:.2f} | {reads:,} | {rate(rows):.2f} |")


def match_record(row, ref, sample):
    n = check_answer(ref, sample)
    u = row['usage']
    off(row)
    rollback = ref['rollbacks'].copy()
    if ref['targetCalls'] + ref['accepted'] == n + 1:
        if len(u['testTokenIDs']) != n + 1:
            raise ValueError('App 未记录命中的结束符')
        rollback[0] += 1
    if (u['mtpProposed'] != ref['draftCalls'] or u['mtpAccepted'] != ref['accepted']
            or u['testDraftBatches'] != ref['verifiedBatches'] or u['testRollbacks'] != rollback
            or u['testPageins'] < u['testPaging']['pageins'] or u['testDraftBands'] != 24):
        raise ValueError('App 草稿、验证批次、回滚或页面事件不符')
    return n


def app_report(folder, app):
    print(verify_apps(app, dynamic=True, multi=True, both=True, different_depths=True))
    print('| 任务 | 版本 | 预热后第一轮调入 | 第二轮调入 | 两轮合计验证批次 | 两轮合计草稿数 |')
    print('| --- | --- | ---: | ---: | ---: | ---: |')
    total = count = 0
    for suite, name in [('code','code'), ('chat','writing')]:
        warm = app/f'warm-{name}.json'
        if read_samples(warm,True) != read_samples(SAVED/f'mapped-app/app-mtp-{name}-plain-1.json',True):
            raise ValueError('预热输出错误')
        for tag, version in [('base','prior'), ('new','rows')]:
            control = run(folder/f'{tag}-{suite}.json',suite,tag)
            events, metrics = [], []
            for r in [1,2]:
                path = app/f'{version}-{name}-{r}.json'
                rows = json.loads(path.read_text())
                for x,y,z in zip(rows,control,read_samples(path, True),strict=True):
                    total += match_record(x,y,z)
                    count += 1
                events.append(sum(x['usage']['testPageins'] for x in rows[1:]))
                metrics.extend(x['usage'] for x in rows[1:])
            graphs = sum(sum(x['testDraftBatches']) for x in metrics)
            drafts = sum(x['mtpProposed'] for x in metrics)
            print(f'| {LABEL[suite]} | {VARIANT[tag]} | {events[0]:,} | {events[1]:,} | {graphs} | {drafts} |')
    print(f'共核对 {count} 条回答，{total} 个可见输出词元与独立引擎逐个一致。')
    if (app/'installed.txt').exists():
        hashes = [line.split()[-1] for line in (app/'versions.txt').read_text().splitlines()[:2]]
        print('保留版本', ['原版','新版'][hashes.index((app/'installed.txt').read_text().strip())])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('app',type=Path,nargs='?')
    args=cli.parse_args()
    matrices(args.folder)
    engine(args.folder)
    if (args.folder/'held').exists():
        engine(args.folder/'held', True)
    if args.app:
        app_report(args.folder, args.app)
