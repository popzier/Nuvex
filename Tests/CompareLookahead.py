"""Compare matched SimulatorMTP baseline runs with the diagnostics from Lookahead.h."""
import argparse
from collections import Counter, namedtuple
from pathlib import Path
import sys

if __package__:
    from .CompareMTP import load, compare, report
else:
    from CompareMTP import load, compare, report


# The first router has no predecessor to predict it. Each later router chooses 8 experts.
LAYERS, PICKS = 39, 8
SLOTS = LAYERS * PICKS
Step = namedtuple("Step", "step raw adjusted prev onTime readyHits done issued correct pages failures")


def validate(row, budget):
    if row.failures:
        raise ValueError(f"预取提示失败 failures={row.failures}")
    if max(row.raw, row.adjusted, row.prev) > SLOTS:
        raise ValueError(f"专家命中数超过每步 {SLOTS} 个位置")
    if row.step == 0 and (row.prev or row.adjusted != row.raw):
        raise ValueError("首步必须满足 prev=0 且 adjusted=raw")
    if not row.done <= row.onTime <= LAYERS:
        raise ValueError(f"层数应满足 done ≤ onTime ≤ {LAYERS}")
    timely = PICKS * row.onTime
    if not (row.readyHits <= timely and 0 <= row.adjusted - row.readyHits <= SLOTS - timely):
        raise ValueError("readyHits 与按时、超时层各自的命中数不符")
    if not row.done * budget <= row.issued <= row.onTime * budget:
        raise ValueError(f"issued 与完成层数、按时层数或每层预算 {budget} 不符")
    if (row.correct > row.issued or
            not 0 <= row.readyHits - row.correct <= timely - row.issued):
        raise ValueError("correct 与已发起组数或 readyHits 不符")
    # Expiration can interrupt a group between banks or pages. Such pages
    # count, but issued increases only after the entire expert was processed.
    if (row.pages > (1 << 64) - 1 or (row.pages and not budget * row.onTime)
            or (row.issued and not row.pages)):
        raise ValueError("pages 与预取预算或已发起的专家组不符")


def read_steps(path, calls, budget):
    expected = ((q, step) for q, n in enumerate(calls, 1) for step in range(n))
    totals = Counter()
    with Path(path).open(encoding="utf-8") as log:
        for line_no, line in enumerate(log, 1):
            line = line.strip()
            if not line.startswith("LES|"):
                continue
            want = next(expected, None)
            if want is None:
                raise ValueError(f"日志第 {line_no} 行多出 LES 记录")
            q, step = want
            fields = line.split("|")[1:]
            try:
                if len(fields) != len(Step._fields) or not all(
                        s.isascii() and s.isdecimal() for s in fields):
                    raise ValueError("LES 应有 11 个非负整数字段")
                row = Step(*map(int, fields))
                if row.step != step:
                    raise ValueError(f"期望 step={step}，实际 step={row.step}")
                validate(row, budget)
            except ValueError as error:
                raise ValueError(f"日志第 {line_no} 行，第 {q} 题第 {step} 步，{error}") from error
            totals.update(row._asdict())
            totals["steps"] += 1
            totals["withPrev"] += step > 0
    missing = next(expected, None)
    if missing is not None:
        raise ValueError(f"缺少第 {missing[0]} 题 step={missing[1]} 起的 LES 记录")
    return totals


def ratio(label, hits, count):
    result = f"{hits}/{count}（{hits / count:.2%}）" if count else "无可统计样本"
    print(f"{label}  {result}")


def report_steps(total, budget):
    layers = total["steps"] * LAYERS
    slots = layers * PICKS
    print(f"共 {total['steps']} 次主模型调用，每次预测 {LAYERS} 层，每层预取预算 {budget} 个专家。")
    ratio("原始预测命中率 raw", total["raw"], slots)
    ratio("误差修正后命中率 adjusted", total["adjusted"], slots)
    ratio("沿用上一步的命中率 prev（仅 step > 0）", total["prev"], total["withPrev"] * SLOTS)
    ratio("按时预测命中占全部专家位置 readyHits", total["readyHits"], slots)
    ratio("按时预测层数 onTime", total["onTime"], layers)
    if budget:
        ratio("按时完整发起预取的层数 done", total["done"], layers)
        ratio("完整发起的专家组占预算 issued", total["issued"], layers * budget)
        ratio("完整预取组命中率 correct/issued", total["correct"], total["issued"])
        ratio("完整命中组占全部专家位置", total["correct"], slots)
        print("issued 统计完整处理的专家组，可能包括超过截止时间才完成的组。命中指该专家实际被选中。")
    else:
        print(f"仅预测，未发起预取。done 记录了 {total['done']} 层在需要前结束空循环。")
    print(f"累计触及或提示 {total['pages']} 页次（含中断组，可重复计数），failures=0。")
    print("日志未区分触页与 madvise 提示，也未测量物理 I/O、页面驻留或磁盘读取成功率。")


def main(args):
    parser = argparse.ArgumentParser(description="核验逐词元输出与逐步专家预取日志")
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("log")
    parser.add_argument("--budget", type=int, choices=range(PICKS + 1), default=4,
                        help="每层最多预取的专家数，默认 4，设为 0 时仅预测")
    options = parser.parse_args(args)
    try:
        path = options.baseline
        baseline = load(path, True)
        path = options.candidate
        candidate = load(path, True)
        compare(baseline, candidate)
        for q, (a, b) in enumerate(zip(baseline, candidate), 1):
            if "targetCalls" not in a or "targetCalls" not in b or a["targetCalls"] != b["targetCalls"]:
                raise ValueError(f"第 {q} 题两组 targetCalls 缺失或不一致")
        path = options.log
        totals = read_steps(path, [r["targetCalls"] for r in candidate], options.budget)
    except (OSError, ValueError, OverflowError) as error:
        return f"{path}  {error}"

    for q, row in enumerate(candidate, 1):
        print(f"第 {q} 题逐个 ID 一致，共 {len(row['tokens'])} 个输出词元，{row['targetCalls']} 次主模型调用。")
    for label, filename, rows in (("基准组", options.baseline, baseline), ("候选组", options.candidate, candidate)):
        print(label, Path(filename).name)
        report(rows)
    report_steps(totals, options.budget)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
