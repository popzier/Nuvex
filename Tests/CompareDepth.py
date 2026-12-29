"""Check every measured reply and aggregate by actual output intervals."""
from pathlib import Path
import sys

if __package__:
    from .CompareMTP import compare, load
else:
    from CompareMTP import compare, load


def stats(rows):
    turns = [r for r in rows if len(r["tokens"]) > 1]
    intervals = sum(len(r["tokens"])-1 for r in turns)
    seconds = sum(r["decodeSeconds"] for r in turns)
    calls = sum(r["targetCalls"] for r in turns)
    verify = sum(r["verifySeconds"] for r in turns)
    draft = sum(r["draftSeconds"] for r in turns)
    first = sum(r["firstTokenSeconds"] for r in turns)
    inputs = sum(r["input"] for r in turns)
    if min(seconds, intervals, calls, first) <= 0:
        raise ValueError("缺少可测量的连续回复")
    print(f'{rows[0]["mode"]:8} {intervals} / {seconds:.4f} s = {intervals/seconds:.2f} token/s, '
          f'{calls} calls, verify {verify*1000/calls:.2f} ms, draft {draft:.4f} s, '
          f'input {inputs}, first {1000*first/len(turns):.1f} ms')
    for i in range(len(turns[0]["proposedByDepth"])):
        hits = sum(r["acceptedByDepth"][i] for r in turns)
        total = sum(r["proposedByDepth"][i] for r in turns)
        print(f'  {i+1}  {hits}/{total}')
    return intervals / seconds


def check(root, suite):
    reference = load(root/f"{suite}-baseline.json", True)
    controls = {"code": "sim-state-code-baseline.json", "chat": "sim-dflash-256-baseline.json"}
    compare(load(Path(__file__).resolve().parents[1]/"Docs"/"Measurements"/controls[suite], True), reference)
    groups = {"baseline": reference, "mtp": [], "dynamic": [], "mtp3": []}
    for tag in ("mtp-1", "dynamic-1", "dynamic-2", "mtp-2", "mtp3"):
        mode = tag.split("-")[0]
        trial = load(root/f"{suite}-{tag}.json", False)
        compare(reference, trial)
        if any(t["mode"] != mode or t.get("draftBands") != 24 for t in trial):
            raise ValueError(f"{suite}-{tag} 预测方式或词表区间不符")
        if groups[mode]:
            for a, b in zip(groups[mode], trial):
                for k in ("proposedByDepth", "acceptedByDepth", "rollbacks", "verifiedBatches"):
                    if a[k] != b[k]:
                        raise ValueError(f"{suite}-{tag} 重复测量的 {k} 不一致")
        groups[mode].extend(trial)
    return groups


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法  python3 Tests/CompareDepth.py 结果目录")
    results = {s: check(Path(sys.argv[1]), s) for s in ("code", "chat")}
    for suite, groups in results.items():
        print(suite)
        rates = {k: stats(v) for k, v in groups.items()}
        print(f'相对单步变化 {rates["dynamic"]/rates["mtp"]-1:+.2%}')
