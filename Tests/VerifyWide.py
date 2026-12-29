"""Validate actual batched generation before comparing longer draft windows."""
from pathlib import Path
import sys

from CompareMTP import HISTOGRAMS, compare, load

SAVED = Path(__file__).resolve().parents[1] / "Docs" / "Measurements"


def verify(folder):
    warm = load(folder / "chat-dynamic7-warm.json", False)
    compare(load(SAVED / "sim-dflash-64-baseline.json", True), warm)
    if any(row["mode"] != "dynamic7" or row["draftBands"] != 24 for row in warm):
        raise ValueError("预热模式或草稿区间不符")
    print("| 任务 | 最多候选 | 第 1 轮 | 第 2 轮 | 输出 token/s | 每轮验证批次 | 验证 ms/批 | 每轮草稿命中 | 第四个及以后命中 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for task, label, repeats in (("code", "编程", 2), ("chat", "写作归纳", 1)):
        reference = load(SAVED / f"tiles-engine/all-{task}-1.json", False)
        baseline = "sim-state-code-baseline.json" if task == "code" else "sim-dflash-256-baseline.json"
        compare(load(SAVED / baseline, True), reference)
        for depth, mode in ((3, "dynamic"), (5, "dynamic5"), (7, "dynamic7")):
            samples, links = [], []
            for i in range(1, repeats + 1):
                path = folder / f"{task}-{mode}-{i}.json"
                rows = load(path, False)
                compare(reference, rows)
                if any(row["mode"] != mode or row["draftBands"] != 24 for row in rows):
                    raise ValueError(f"{path} 运行参数不符")
                if task == "code" and not all(r["verifiedBatches"][depth] > 0 for r in rows[1:]):
                    raise ValueError(f"{path} 没有覆盖最长的预测窗口")
                if samples or depth == 3:
                    prior = samples[:3] if samples else reference
                    if any(a[k] != b[k] for a, b in zip(prior, rows) for k in HISTOGRAMS):
                        raise ValueError(f"{path} 相同配置的命中或回退发生变化")
                samples.extend(rows)
                links.append(f"[{rate(rows):.2f}]({folder.name}/{path.name})")
            if repeats == 1:
                links.append("—")
            long = [r for r in samples if len(r["tokens"]) > 1]
            def total(key):
                return sum(row[key] for row in long)
            calls = total("targetCalls")
            def extra(key):
                return sum(sum(r[key][3:]) for r in long)//repeats
            proposed = extra('proposedByDepth')
            later = f"{extra('acceptedByDepth')}/{proposed}" if proposed else "—"
            print(f"| {label} | {depth} | {' | '.join(links)} | {rate(samples):.2f} | {calls//repeats} | "
                  f"{1000 * total('verifySeconds')/calls:.2f} | {total('accepted')//repeats}/{total('draftCalls')//repeats} | "
                  f"{later} |")


def rate(rows):
    return sum(len(row["tokens"])-1 for row in rows) / sum(row["decodeSeconds"] for row in rows)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法  python3 -B Tests/VerifyWide.py 结果目录")
    verify(Path(sys.argv[1]))
