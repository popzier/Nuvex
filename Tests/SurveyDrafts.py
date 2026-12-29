"""Replay causal proposal lengths on independently probed greedy prefixes.

The probe observes seven potential guesses but the simulated online policy
only sees a gap once that guess has already been charged. No timing model.
"""
import json
import math
from pathlib import Path
import sys

import CompareMTP

SAVED = Path(__file__).resolve().parents[1] / "Docs" / "Measurements"
LIMIT = 256
DEPTH = 7
END = 248046


def validate(row, reference):
    tokens = row["tokens"]
    probes = row["probes"]
    if row["draftBands"] != 24 or tokens != reference["tokens"] or any(
            type(t) is not int for t in tokens) or row["question"] != reference["question"] or row["input"] != reference["input"]:
        raise ValueError("题目、词元或词表区间不符")
    short = len(tokens) < LIMIT
    if (row.get("eog") != (END if short else None) or len(probes) != len(tokens)-1+int(short)):
        raise ValueError("结束符或探测位置数不符")
    for i, p in enumerate(probes):
        ids, gaps = p["ids"], p["gaps"]
        cap = min(DEPTH, LIMIT-i-2)
        if (len(ids) != len(gaps) or len(ids) > cap or
                (len(ids) < cap and (not ids or ids[-1] != END)) or END in ids[:-1] or
                any(type(t) is not int or not 0 <= t < 248320 for t in ids) or
                any(type(g) not in (int, float) or not math.isfinite(g) or g < 0 for g in gaps)):
            raise ValueError(f"第 {i+1} 个位置的预测或分差无效")


def choose(gaps, recent, depth, threshold):
    # Negative threshold denotes a fixed depth independent of history.
    bound = depth if threshold < 0 or sum(recent) >= 13 else 1
    count = 0
    for gap in gaps[:bound]:
        count += 1
        if gap < threshold:
            break
    return count


def replay(row, depth=3, threshold=3):
    if not 1 <= depth <= DEPTH:
        raise ValueError("不支持的预测长度")
    truth = row["tokens"] + ([row["eog"]] if row.get("eog") is not None else [])
    probes = row["probes"]
    proposed, accepted, rolled = ([0]*depth for _ in range(3))
    batches = [0]*(depth+1)
    recent, pos = [], 0
    while pos < len(probes):
        p = probes[pos]
        n = choose(p["gaps"], recent, depth, threshold)
        batches[n] += 1
        keep = 0
        for j, token in enumerate(p["ids"][:n]):
            proposed[j] += 1
            if j == keep and pos+j+1 < len(truth) and token == truth[pos+j+1]:
                keep += 1
                accepted[j] += 1
        if keep < n:
            rolled[n-keep-1] += 1
        if n:
            recent = recent[-15:]+[int(keep > 0)]
        pos += 1+keep
    return dict(targetCalls=sum(batches), draftCalls=sum(proposed),
                accepted=sum(accepted), proposedByDepth=proposed,
                acceptedByDepth=accepted, rollbacks=rolled, verifiedBatches=batches)


def load(folder, task):
    reference = CompareMTP.load(SAVED / f"tiles-engine/all-{task}-1.json", False)
    rows = json.loads((folder / f"{task}.json").read_text(encoding="utf-8"))
    if len(rows) != len(reference):
        raise ValueError("探测题数不符")
    for row, ref in zip(rows, reference):
        validate(row, ref)
    # Sequential probes and batched verification can reach the same token
    # through different floating-point paths. Report this discrepancy, and
    # never use the sweep as an exact prediction of batched execution.
    def counts(data):
        return "/".join(str(sum(r[k] for r in data[1:])) for k in ("targetCalls", "draftCalls", "accepted"))
    print(f"{task}  三步动态验证批次/提案/命中，探测 {counts([replay(r) for r in rows])}，"
          f"实际 {counts(reference)}")
    return rows


def report(rows, task):
    print(f"{task}  下列数字来自逐位置探测，回答与实测逐词元一致")
    print("策略 上限 主模型批次 草稿次数 命中数 最后一层命中")
    for setting, threshold in (("动态", 3), ("固定", -1)):
        for depth in range(1, DEPTH+1):
            data = [replay(r, depth, threshold) for r in rows[1:]]
            def total(key, last=False):
                return sum(d[key][-1] if last else d[key] for d in data)
            print(f"{setting} {depth:2} {total('targetCalls'):4} {total('draftCalls'):4} {total('accepted'):4} "
                  f"{total('acceptedByDepth', True)}/{total('proposedByDepth', True)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法  python3 -B Tests/SurveyDrafts.py 记录目录")
    for task in ("code", "chat"):
        report(load(Path(sys.argv[1]), task), task)
