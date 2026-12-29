"""Validate the four small CPU kernels, paired IQ2 sign replay and full App."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from CompareAnswers import read_samples
from CompareMTP import compare, load, HISTOGRAMS
from ReportLinear import LABEL, SAVED, off, match_record
from ReportOther import read
from VerifyMatrix import replay
from VerifyRowKernels import app_rate, rate, verify_apps
from ReportResident import budget

ORDER = ['warm','base1','gate1','both1','both2','gate2','base2']
VERSIONS = {'base':'原版', 'gate':'门控', 'both':'门控与复制'}


def control(name):
    return load(SAVED/'linear-engine'/f'new-{name}.json', False)


def check_dispatch(line, mode):
    parts = line.split('|')
    if len(parts) != 7 or parts[0] != 'GATE':
        raise ValueError('缺少主模型调度记录')
    kind, w, *hits = map(int, parts[1:])
    expected = [80,40] if mode & 1 else [0,0]
    # The final residual gather is also eligible with up to 3 rows.
    expected += [90 + int(w < 4),30] if mode & 2 else [0,0]
    if w not in range(1,5) or kind != mode or hits != expected:
        raise ValueError(f'实际调度不符 {line} 预期 {mode} {expected}')
    return w


def paired(folder, task):
    groups = [json.loads(x) for x in (folder/f'{task}.jsonl').read_text().splitlines()]
    if [g['name'] for g in groups] != ORDER:
        raise ValueError('单次加载的测量顺序不符')
    dispatches = iter((folder/f'{task}.txt').read_text().splitlines())
    ref = control(task)
    results = {}
    with TemporaryDirectory() as tmp:
        dst = Path(tmp)/'actual.json'
        for group in groups:
            name = group['name']
            dst.write_text(json.dumps(group['rows']))
            rows = load(dst, False)
            compare(ref,rows)
            mode = 1 if name.startswith('gate') else 3 if name.startswith('both') else 0
            for x, y in zip(ref, rows, strict=True):
                off(y)
                if (y.get('draftBands') != 24 or y['mode'] != 'dynamic' or
                        any(x[k] != y[k] for k in HISTOGRAMS)):
                    raise ValueError('预测和验证的配置、批次或命中发生变化')
                counts = Counter(check_dispatch(next(dispatches,''),mode) for _ in range(y['targetCalls']))
                if [counts[i] for i in range(1,5)] != y['verifiedBatches']:
                    raise ValueError('实测调度与验证行数不一致')
            results[name] = rows[1:]
    if next(dispatches,None) is not None:
        raise ValueError('多余的内核调度')
    return results


def resident(folder):
    print('| 题组 | 版本 | 首轮 | 次轮 | 两轮合并 token/s | 验证 ms/批 | 两轮调入 |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
    for task in ('code','chat'):
        runs = paired(folder/'resident',task)
        for tag, label in VERSIONS.items():
            a, b = [runs[tag+str(i)] for i in (1,2)]
            v = sum(r['verifySeconds'] for r in a+b)*1000/sum(r['targetCalls'] for r in a+b)
            p,q = [sum(off(r)['pageins'] for r in group) for group in [a,b]]
            print(f'| {LABEL[task]} | {label} | {rate(a):.2f} | {rate(b):.2f} | {rate(a+b):.2f} | '
                  f'{v:.2f} | {p:,} / {q:,} |')


def profile(folder):
    print('| 任务 | 版本 | 多路门控 | 注意力门控 | 历史取行 | 拼接 | 四项合计 | 其余类总计 | 整图 |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for task in ['code','chat']:
        layout = None
        for arm,label in [('before','原版'), ('after','门控与复制')]:
            graphs = read(folder/arm,task)
            widths = [w for w,_,_ in graphs]
            if layout is None:
                layout = widths
            if layout != widths:
                raise ValueError('同一次验证的行数不同')
            samples = []
            for w,times,groups in graphs:
                bins = [[],[],[],[]]
                for key, data in groups.items():
                    op,role,src,_,shape = key
                    if op == 'DSV4_HC_PRE': bins[0].append(data)
                    if op == 'SIGMOID' and shape[0] in (128,256): bins[1].append(data)
                    if op == 'GET_ROWS' and shape[1] <= 3 and src in ('conv_hist','cache_spv_l','cache_spk_l'): bins[2].append(data)
                    if op == 'CONCAT' and shape == (8192,w+3,1,1): bins[3].append(data)
                if [sum(d[0] for d in b) for b in bins] != [80,40,90,30]:
                    raise ValueError('每图四项调度次数错误')
                cells = [sum(d[1] for d in b) for b in bins]
                samples.append(cells + [sum(cells),times[10],sum(times)])
            numbers = ' | '.join(f'{median(v)/1000:.3f}' for v in zip(*samples))
            print(f'| {LABEL[task]} | {label} | {numbers} |')


def sign_run(lines, width):
    counts = []
    for i, kind in enumerate(('gate-up','down','unexpected')):
        marker, tag, a, b = lines[i].split('|')
        if marker != 'TILES' or tag != kind or int(a) != int(b) or (int(a) != 0 if i==2 else int(a)<=0):
            raise ValueError('IQ2 热身调度不符')
        counts.append(int(a))
    return counts, replay(lines[3:],width,signs=True)


def signs(folder):
    print('| 任务 | 验证行数 | 上投影与门控分块 | 下投影分块 | 原版 ms | 双符号码表 ms | 新版较快批数 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for task,w in [('code',2),('code',3),('code',4),('chat',2)]:
        rows = (folder/f'{task}-{w}.txt').read_text().splitlines()
        (g,d,_),(_,a,b) = sign_run(rows,w)
        wins = sum(y < x for x,y in zip(a,b,strict=True))
        print(f'| {LABEL[task]} | {w} | {g:,} | {d:,} | {median(a):.3f} | {median(b):.3f} | {wins}/24 |')


def costs(folder):
    print('| 题组 | 批均输出间隔 | 实际验证 ms | 200 token/s 预算 ms | 4 行样本 | 4 行整图 ms | 路由专家 ms | 其余矩阵 ms |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for task in ['code','chat']:
        runs = paired(folder/'resident',task)
        _,_,avg,_,elapsed,allowed = budget(runs['both1']+runs['both2'])
        # Excludes work outside the CPU graph, including proposals.
        fours = [t for w,t,_ in read(folder/'after',task) if w == 4]
        if not fours:
            raise ValueError('没有四行验证图')
        def typical(value):
            return median(value(t) for t in fours)/1000
        print(f'| {LABEL[task]} | {avg:.2f} | {elapsed:.2f} | {allowed:.2f} | {len(fours)} | '
              f'{typical(sum):.2f} | {typical(lambda x:x[0]):.2f} | {typical(lambda x:sum(x[2:10])):.2f} |')


def app(folder):
    print(verify_apps(folder,dynamic=True,multi=True,both=True))
    n = total = 0
    pages = []
    hashes = [line.split()[-1] for line in (folder/'versions.txt').read_text().splitlines()[:2]]
    if hashes[0] != (SAVED/'linear-app/installed.txt').read_text().strip():
        raise ValueError('基准与上一轮保留的版本不同')
    for task, suite in [('code','code'),('chat','writing')]:
        ref = control(task)
        for arm in ['warm','prior','rows']:
            values = []
            for i in ((1,) if arm == 'warm' else (1,2)):
                path = folder/(f'warm-{suite}.json' if arm == 'warm' else f'{arm}-{suite}-{i}.json')
                rows = json.loads(path.read_text())
                for r,base,sample in zip(rows,ref,read_samples(path,True),strict=True):
                    tokens = match_record(r,base,sample)
                    if arm != 'warm':
                        n += 1
                        total += tokens
                long = [r['usage'] for r in rows[1:]]
                values.append((app_rate(long),sum(u['testPageins'] for u in long)))
            if arm == 'warm':
                pages.append(f'| {LABEL[task]} | {values[0][0]:.2f} | {values[0][1]:,} |')
            else:
                pages[-1] += f' {values[0][1]:,} | {values[1][1]:,} |'
    print(f'{n} 条正式记录与基准一致，核对 {total:,} 个可见词元。')
    print('| 任务 | 预热 token/s | 预热调入 | 原版首轮 | 原版次轮 | 新版首轮 | 新版次轮 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    print(*pages,sep='\n')
    if (folder/'installed.txt').exists():
        installed = (folder/'installed.txt').read_text().strip()
        print('模拟器保留', ['原版','新版'][hashes.index(installed)])


if __name__ == '__main__':
    funcs = dict(resident=resident,profile=profile,signs=signs,app=app,costs=costs)
    cli = argparse.ArgumentParser()
    cli.add_argument('report',choices=funcs)
    cli.add_argument('folder',type=Path)
    args = cli.parse_args()
    funcs[args.report](args.folder)
