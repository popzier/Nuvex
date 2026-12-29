#!/usr/bin/env python3
"""Offline counterfactual only. No tree is executed. No token is inferred from a future probe."""
import argparse
import collections
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import CompareMTP as M
import SurveyDrafts as S

MODES = ('baseline', 'mtp', 'mtp2', 'mtp3', 'dynamic')
PLANS = ('dynamic', 'single', 'root-2', 'root-3', 'root-2+next', 'gap-2', 'gap-3',
         'gap-2+next', 'gap-23', 'second-split', 'either-split', 'gap-23+high', 'high')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def real(v):
    return type(v) in (float, int) and math.isfinite(v) and v >= 0


def validate(row, ref):
    S.validate(row, ref)
    require(0 < len(row['tokens']) <= S.LIMIT and all(0 <= t < 248320 and t != S.END for t in row['tokens']),
            'invalid visible sequence')
    require(row.get('eog') is None or type(row['eog']) is int, 'invalid end marker')
    for i, p in enumerate(row['probes']):
        keys = ('ids', 'seconds', 'thirds', 'gaps', 'thirdGaps')
        require(all(isinstance(p[k], list) and len(p[k]) == len(p['ids']) for k in keys), f'lengths at {i}')
        mask = int(p['maskHex'], 16)
        require(0 < mask < (1 << 61) and (mask >> 60) == 1 and bin(mask).count('1') == 25, f'mask at {i}')
        for a, b, c, g, h in zip(*(p[k] for k in keys)):
            require(len({a, b, c}) == 3 and all(type(t) is int and 0 <= t < 248320
                    and ((mask >> (t // 4096)) & 1) for t in (a,b,c)), f'invalid candidates at {i}')
            # The Swift probe checks the two raw logits for ties. Equal rounded
            # differences alone do not necessarily prove a tie between #2/#3.
            require(real(g) and real(h) and h >= g and (g > 0 or a < b)
                    and (h > 0 or b < c), f'invalid margins at {i}')


def load(folder, suite):
    runs = {}
    for mode in MODES:
        records = M.load(folder / f'{suite}-{mode}.json', mode == 'baseline')
        if runs:
            M.compare(runs['baseline'], records)
        runs[mode] = records
        for r in records:
            require(r['mode'] == mode and r.get('draftBands') in ((None, 0) if mode == 'baseline' else (24,)),
                    f'unexpected configuration {mode}')
            times = r['verifyByWidth']
            batches = r['verifiedBatches']
            require(isinstance(times, list) and len(times) == len(batches)
                    and all(real(t) and bool(t) == bool(b) for t,b in zip(times,batches))
                    and math.isclose(sum(times), r['verifySeconds'], rel_tol=1e-8, abs_tol=1e-7),
                    f'invalid per-width times {mode}')
    return validate_probes(folder, suite, runs), runs


def validate_probes(folder, suite, runs):
    rows = json.loads((folder / f'{suite}.json').read_text(encoding='utf-8'))
    require(len(rows) == 3, 'expected three questions')
    require(len(rows[0]['tokens']) == 1 and all(len(r['tokens']) > 1 for r in rows[1:]), 'bad control or empty answer')
    for row, ref in zip(rows, runs['baseline']):
        validate(row, ref)
    return rows


def profile(folder, suite):
    import ReportDynamic as D
    require(suite in ('chat','code'), 'profile supports chat and code only')
    src = S.SAVED / 'paging-engine/profile'
    groups = {}
    for task in ('chat','code'):
        run = M.load(src / f'{task}.json', False)
        base = 'sim-state-code-baseline' if task == 'code' else 'sim-dflash-256-baseline'
        baseline = M.load(S.SAVED / f'{base}.json', True)
        M.compare(baseline, run)
        require(all(r['mode'] == 'dynamic' and r.get('draftBands') == 24 for r in run), 'wrong profile')
        groups[task] = D.parse((src / f'{task}.txt').read_text().splitlines(), run)
        if task == suite:
            runs = dict(dynamic=run, baseline=baseline)
    rows = validate_probes(folder, suite, runs)
    original = json.loads((S.SAVED / 'draft-survey' / f'{suite}.json').read_text(encoding='utf-8'))
    require(len(original) == 3, 'missing original probe')
    for row, prior, baseline in zip(rows, original, runs['baseline']):
        S.validate(prior, baseline)
        require(all(p['ids'] == q['ids'] and p['gaps'] == q['gaps']
                    for p, q in zip(row['probes'], prior['probes'])), 'original probe changed')
    print(f'{suite} 与原始 draft-survey 所有位置、各深度的首选 ID 和分差完全相同。')
    gs = groups[suite]
    dyn = runs['dynamic'][1:]
    overhead = (1e3*sum(r['verifySeconds'] for r in dyn)
                - sum(sum(t) for bucket in gs.values() for t in bucket)/1e3)/sum(r['targetCalls'] for r in dyn)
    print(f'{suite} profile 平均每批图外验证 {overhead:.3f} ms，按批加回。')
    samples, widths, pooled = [], {}, {}
    for i in range(1,5):
        local = gs.get(i, [])
        combined = groups['chat'].get(i, []) + groups['code'].get(i, [])
        source = local or combined
        samples.append(len(source))
        widths[i] = overhead + sum(map(sum, source))/1e3/len(source)
        pooled[i] = overhead + sum(map(sum, combined))/1e3/len(combined)
        if not local:
            print(f'{suite} 缺少 {i} 行图，借用另一套的 {len(source)} 条，仅影响尾批。')
    return rows, runs, widths, samples, pooled


def choose(probe, recent, plan, threshold, third):
    """Return prefix-closed (token path, last node rank) pairs and charged NextN calls.

    Each successive access to a *later* gap is after paying for that call.
    Any second/third-ranked node is a leaf. No off-path continuation was probed.
    """
    a = probe['ids']
    if not a:
        return [], 0
    nodes = [((a[0],), 1)]
    calls = 1
    if plan == 'single':
        return nodes, calls
    g = probe['gaps'][0]
    low = g < threshold
    if plan.startswith('root-') or (low and plan in ('gap-2', 'gap-3', 'gap-2+next', 'gap-23',
                                                     'either-split', 'gap-23+high')):
        nodes.append(((probe['seconds'][0],), 2))
        if plan in ('root-3','gap-3') or (plan in ('gap-23','either-split','gap-23+high')
                                         and probe['thirdGaps'][0] < third):
            nodes.append(((probe['thirds'][0],), 3))
        elif plan.endswith('+next') and len(a) > 1:
            calls += 1
            nodes.append(((a[0], a[1]), 1))
        return nodes, calls
    eligible = sum(recent) >= 13 or (plan in ('gap-23+high','high') and g >= 5)
    if eligible and g >= 3 and len(a) > 1:
        calls += 1
        nodes.append(((a[0], a[1]), 1))
        gap2 = probe['gaps'][1]
        if gap2 < threshold and plan in ('second-split','either-split'):
            nodes.append(((a[0], probe['seconds'][1]), 2))
        elif gap2 >= 3 and len(a) > 2:
            calls += 1
            nodes.append(((a[0], a[1], a[2]), 1))
    return nodes, calls


def replay(row, plan, threshold=1., third=2.):
    truth = row['tokens'] + ([row['eog']] if row.get('eog') is not None else [])
    stats = collections.Counter()
    pos, recent = 0, []
    while pos < len(row['probes']):
        p = row['probes'][pos]
        nodes, calls = choose(p, recent, plan, threshold, third)
        paths = {path:rank for path, rank in nodes}
        require(len(nodes) <= 3 and len(nodes) == len(paths) and calls == sum(r == 1 for r in paths.values())
                and all(len(p) == 1 or p[:-1] in paths for p in paths), 'tree not prefix-closed or extra drafts')
        # Start evaluating only after the complete plan has been chosen.
        stats['targets'] += 1
        stats['drafts'] += calls
        stats[1+len(nodes)] += 1
        stats['forks'] += int(len(nodes) > calls)
        stats['offered2'] += sum(r == 2 for r in paths.values())
        stats['offered3'] += sum(r == 3 for r in paths.values())
        keep = 0
        for length in range(1, len(nodes)+1):
            end = pos+1+length
            if end > len(truth):
                break
            rank = paths.get(tuple(truth[pos+1:end]))
            if not rank:
                break
            keep += 1
            end_marker = truth[end-1] == S.END
            stats['accepted'] += 1
            stats['matchedEnd'] += int(end_marker)
            if not end_marker:
                stats[f'hit{rank}'] += 1
            if end_marker:
                break
        if nodes:
            recent = recent[-15:] + [int(p['ids'][0] == truth[pos+1])]
        pos += 1 + keep
    stats['intervals'] = len(row['tokens'])-1
    require(pos == len(row['probes'])+stats['matchedEnd'] and stats['matchedEnd'] <= 1,
            'wrong terminal accounting')
    if plan == 'dynamic':
        ref = S.replay(row)
        require([stats[k] for k in ('targets', 'drafts', 'accepted')] ==
                [ref[k] for k in ('targetCalls', 'draftCalls', 'accepted')]
                and [stats[i] for i in range(1,5)] == ref['verifiedBatches'], 'dynamic control diverged')
    return stats


def opportunities(rows, threshold, third):
    # Each opportunity is a dynamic root, not every probed position. Marginal
    # hits exclude EOG; replays below account for skipping future root positions.
    groups = collections.defaultdict(collections.Counter)
    for row in rows:
        truth = row['tokens'] + ([row['eog']] if row.get('eog') is not None else [])
        pos, recent = 0, []
        while pos < len(row['probes']):
            p = row['probes'][pos]
            n = S.choose(p['gaps'], recent, 3, 3)
            keep = 0
            for j,t in enumerate(p['ids'][:n]):
                if pos+j+1 >= len(truth) or truth[pos+j+1] != t:
                    break
                keep += 1
            if n:
                recent = recent[-15:]+[int(keep > 0)]
                chosen = truth[pos+1]
                if chosen != S.END:
                    first = p['gaps'][0] < threshold
                    close = p['thirdGaps'][0] < third
                    key = 'low+close3' if first and close else 'low+far3' if first else 'other'
                    groups[key]['n'] += 1
                    for name in ('ids','seconds','thirds'):
                        groups[key][name] += int(p[name][0] == chosen)
            pos += 1+keep
    for key, c in sorted(groups.items()):
        print(f'  {key:12} n={c["n"]:3}   A {c["ids"]:3}   B {c["seconds"]:3} ({c["seconds"]/c["n"]:.1%})'
              f'   C {c["thirds"]:3} ({c["thirds"]/c["n"]:.1%})')


def costs(folder, suite):
    rows, runs = load(folder, suite)
    widths, samples = {}, []
    for i, mode in enumerate(MODES[:-1]):
        timed = runs[mode][1:]
        n = sum(r['verifiedBatches'][i] for r in timed)
        require(n > 0, f'no {i+1}-row timing')
        samples.append(n)
        widths[i+1] = 1e3 * sum(r['verifyByWidth'][i] for r in timed) / n
    return rows, runs, widths, samples, None


def report(folder, suite, threshold, third, fork_ms, replay_ms, use_profile):
    rows, runs, widths, samples, pooled = (profile if use_profile else costs)(folder, suite)
    actual = runs['dynamic'][1:]
    actual_ms = 1e3 * sum(r['decodeSeconds'] for r in actual)
    totals = [sum(r[k] for r in actual) for k in ('targetCalls','draftCalls','accepted')]
    draft_ms = (1e3*sum(r['draftSeconds'] for r in actual)-replay_ms*totals[2])/totals[1]
    require(draft_ms > 0, 'negative draft cost after replay correction')
    for row in rows: # include arithmetic in correctness checks only
        replay(row, 'dynamic')
    stats = {plan:sum((replay(row, plan, threshold, third) for row in rows[1:]), collections.Counter())
             for plan in PLANS}
    ref = stats['dynamic']
    def charge(stat, w=widths, d=draft_ms):
        return (sum(w[i]*stat[i] for i in w) + d*stat['drafts'] +
                replay_ms*(stat['accepted']-stat['matchedEnd']) + fork_ms*stat['forks'])
    tps = 1000*ref['intervals']/actual_ms
    print(f'\n{suite}  已核对三题全部可见 ID，算术题不计速。两题实测 dynamic {tps:.2f} token/s。')
    print('主模型均值 ms/批（图内加均摊图外）' if use_profile else '实测主模型均值 ms/批（1 行为 baseline）', '  '.join(
        f'{i}行 {widths[i]:.3f}×{samples[i-1]}' for i in widths))
    print(f'草稿 {draft_ms:.3f} ms/次，另计命中回放 {replay_ms:g} ms/词，分叉 {fork_ms:g} ms/批。')
    print(f'实测与逐位置回放的主批/草稿/命中 {totals} vs {[ref[k] for k in ("targets","drafts","accepted")]}。')
    print(f'逐位置 dynamic 根节点机会（不含结束符），低分差 < {threshold:g}，第三名近 < {third:g}')
    opportunities(rows[1:], threshold, third)
    print('策略             主批 草稿  宽度1/2/3/4    二命中/给出 三命中/给出   估算t/s   相对动态  剩余ms/分叉')
    for plan, c in stats.items():
        budget = charge(ref)-charge(c)
        corrected = actual_ms-budget
        require(corrected > 0, 'invalid timing extrapolation')
        estimate = 1e3*c['intervals']/corrected
        slack = f"{budget/c['forks']:+.2f}" if c['forks'] else '-'
        widths_text = '/'.join(str(c[i]) for i in widths)
        print(f"{plan:15} {c['targets']:4} {c['drafts']:4} {widths_text:15} "
              f"{c['hit2']:3}/{c['offered2']:<3}    {c['hit3']:3}/{c['offered3']:<3}    "
              f"{estimate:6.2f} {estimate/tps-1:+9.2%}   {slack:>6}")
    print('以实际 dynamic 解码时长加逐位置回放成本差。B/C 命中只计可见词元，分母含结束符提案。')
    if pooled:
        print('敏感性（较 dynamic 吞吐变化）分别使用每组耗时、两组合并耗时、额外行耗时减半、草稿成本上下浮动 25%。')
        print('策略                本题     合并     半价     草稿低   草稿高')
        cheap = {i:widths[i] if i<3 else widths[2]+(widths[i]-widths[2])/2 for i in widths}
        for plan in ('gap-2','gap-3','gap-23','second-split','gap-23+high','high'):
            def delta(w,d=1.):
                saved = charge(ref,w,d*draft_ms)-charge(stats[plan],w,d*draft_ms)
                return actual_ms/(actual_ms-saved)-1
            rates = [delta(widths),delta(pooled),delta(cheap),delta(widths,.75),delta(widths,1.25)]
            print(f'{plan:15}', ' '.join(f'{v:+7.2%}' for v in rates))
    print('树性能仅为估算。未测树掩码、状态复制、分支专家差异和额外取排名成本，末批按整批近似。')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('suites', nargs='*', default=['chat','code'])
    cli.add_argument('--profile', action='store_true', help='Use validated historical paging-engine/profile instead of separate timing runs')
    cli.add_argument('--folder', type=Path, default=S.SAVED/'linear-engine/probes')
    cli.add_argument('--gap', type=float, default=1.)
    cli.add_argument('--third', type=float, default=2.)
    cli.add_argument('--fork-ms', type=float, default=0.)
    cli.add_argument('--replay-ms', type=float, default=0.)
    args = cli.parse_args()
    require(all(real(x) for x in (args.gap,args.third,args.fork_ms,args.replay_ms)), 'invalid costs or gaps')
    for suite in args.suites:
        require(suite in ('chat','code','mixed','languages'), 'invalid suite')
        report(args.folder, suite, args.gap, args.third, args.fork_ms, args.replay_ms, args.profile)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, IndexError, ZeroDivisionError) as e:
        raise SystemExit(f'核验失败  {e}') from e
