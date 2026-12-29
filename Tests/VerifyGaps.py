"""Check a causal confidence policy against greedy output and repeated trials."""
from pathlib import Path
import sys

from CompareMTP import HISTOGRAMS, compare, load
from VerifyWide import rate

SAVED = Path(__file__).resolve().parents[1] / "Docs" / "Measurements"


def sample(path, baseline, expected):
    rows = load(path, False)
    compare(baseline, rows)
    if any(row["mode"] != expected or row["draftBands"] != 24 for row in rows):
        raise ValueError(f"{path} 预测模式或投影区间错误")
    return rows


def verify(folder):
    sample(folder / "chat-feedback-warm.json", load(SAVED / "sim-dflash-64-baseline.json", True), "feedback")
    lines = ["| 任务 | 预测规则 | 第一轮 | 第二轮 | 合并 token/s | 每轮验证批次 | 每轮命中 | 每轮三候选批次 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for task, label, path in (
        ("code", "编程", SAVED / "sim-state-code-baseline.json"),
        ("chat", "写作归纳", SAVED / "sim-dflash-256-baseline.json"),
        ("mixed", "新题", folder / "mixed-baseline-1.json"),
    ):
        control = load(path, True)
        if task == "mixed":
            if (not control[1]["question"].startswith("把周一到周日的七天早餐计划整理成 JSON 数组") or
                    not control[2]["question"].startswith("假设你负责一间社区图书馆") or
                    any(r.get("draftBands") != 0 for r in control)):
                raise ValueError("需使用独立新题和普通解码")
        for mode, name in (("dynamic", "原规则"), ("feedback", "按命中调整分差")):
            previous, trials, links = None, [], []
            for order in (1, 2):
                file = folder / f"{task}-{mode}-{order}.json"
                rows = sample(file, control, mode)
                if previous and any(a[k] != b[k] for a, b in zip(rows, previous) for k in HISTOGRAMS):
                    raise ValueError(f"{file} 两轮的候选统计不符")
                previous = rows
                trials.extend(rows)
                links.append(f"[{rate(rows):.2f}]({folder.name}/{file.name})")
            long = [r for r in previous if len(r["tokens"]) > 1]
            if len(long) != 2:
                raise ValueError(f"{task} 长答数不符")
            def total(key):
                return sum(row[key] for row in long)
            triples = sum(row["verifiedBatches"][3] for row in long)
            lines.append(f"| {label} | {name} | {' | '.join(links)} | {rate(trials):.2f} | "
                         f"{total('targetCalls')} | {total('accepted')}/{total('draftCalls')} | {triples} |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法  python3 -B Tests/VerifyGaps.py 记录目录")
    print(verify(Path(sys.argv[1])))
