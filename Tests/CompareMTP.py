"""Validate SimulatorMTP output before comparing continuous decode speeds."""
import json
import math
from pathlib import Path
import sys


DEPTH = {"baseline": 0, "mtp": 1, "mtp2": 2, "mtp3": 3, "adaptive": 3, "dynamic": 3, "feedback": 3,
         "confident": 1, "lookup": 3, **{f"dflash{i}": i for i in range(1, 8)},
         **{f"{name}{i}": i for i in range(4, 8) for name in ("mtp", "dynamic")}}
HISTOGRAMS = ("proposedByDepth", "acceptedByDepth", "rollbacks", "verifiedBatches")
NEW_FIELDS = {"targetCalls", *HISTOGRAMS}


def count(value):
    return type(value) is int and value >= 0


def depth_of(row):
    # The original prompt-lookup trial allowed seven proposals per batch.
    guesses = row.get("proposedByDepth")
    if row["mode"] == "lookup" and isinstance(guesses, list) and len(guesses) == 7:
        return 7
    return DEPTH[row["mode"]]


def validate_stats(row):
    mode = row["mode"]
    n = len(row["tokens"])
    proposed, accepted = row.get("draftCalls"), row.get("accepted")
    if not count(proposed) or not count(accepted) or accepted > proposed:
        raise ValueError("draftCalls 或 accepted 计数无效")
    if mode == "baseline" and proposed:
        raise ValueError("基准组不应产生提案")

    # The original benchmark measured only single-proposal verification calls.
    if not NEW_FIELDS.intersection(row) and mode in ("baseline", "mtp"):
        if proposed > n:
            raise ValueError("旧版单步提案数超过输出词元数")
        return

    calls = row.get("targetCalls")
    depth = depth_of(row)
    if not count(calls) or not 1 <= calls <= n:
        raise ValueError("targetCalls 计数无效")
    for key in HISTOGRAMS:
        values = row.get(key)
        size = depth + int(key == "verifiedBatches")
        if not isinstance(values, list) or len(values) != size or not all(map(count, values)):
            raise ValueError(f"{key} 应为含 {size} 个非负整数的数组")
    guesses, hits, rolled, batches = (row[key] for key in HISTOGRAMS)
    if sum(batches) != calls or sum(guesses) != proposed or sum(hits) != accepted:
        raise ValueError("直方图总数与 targetCalls、draftCalls 或 accepted 不符")

    # batches[k] counts k proposals verified with one current token. Every
    # accepted proposal requires all earlier proposals in the batch to match.
    for i in range(depth):
        if guesses[i] != sum(batches[i + 1:]):
            raise ValueError(f"第 {i+1} 层 proposedByDepth 与 verifiedBatches 不符")
        if hits[i] > guesses[i] or (i and hits[i] > hits[i - 1]):
            raise ValueError(f"第 {i+1} 层 acceptedByDepth 超过可命中数")

    # Hitting the output limit leaves one final token unevaluated. A matched
    # end marker counts as accepted but is never appended to tokens.
    delta = calls + accepted - n
    if abs(delta) > 1:
        raise ValueError("targetCalls 加 accepted 与输出词元数不符")
    tails = rolled.copy()
    missing = proposed - accepted - sum(k * v for k, v in enumerate(tails, 1))
    if mode == "lookup" and delta == 1 and 0 < missing < depth:
        # A copied prompt suffix can contain an end marker before its last
        # token. emit() then exits before rolling back the one unused tail.
        tails[missing - 1] += 1
    elif missing:
        raise ValueError("rollbacks 按回滚长度加权后与未命中词元数不符")
    for i in range(depth):
        if (guesses[i] - hits[i] > sum(tails) or
                sum(tails[i:]) > min(guesses[i], calls - hits[depth - i - 1])):
            raise ValueError(f"rollbacks 与第 {i+1} 层提案或命中数不符")


def load(path, baseline):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("需要与 SimulatorMTP 一致的三道题")
    for i, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("题目记录应为对象")
            mode = row.get("mode")
            if (not isinstance(mode, str) or mode not in DEPTH or
                    (mode == "baseline") != baseline or mode != rows[0]["mode"]):
                raise ValueError(f"模式不符或混用模式 {mode!r}")
            if not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError("题目缺失或为空")
            if not count(row.get("input")) or not row["input"]:
                raise ValueError("输入词元计数无效")
            ids = row.get("tokens")
            if not isinstance(ids, list) or not ids or not all(map(count, ids)):
                raise ValueError("缺少有效的 token ID 序列")
            for key in ("decodeSeconds", "draftSeconds", "verifySeconds", "firstTokenSeconds", "totalSeconds"):
                t = row.get(key)
                if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
                    raise ValueError(f"{key} 耗时无效")
            if (len(ids) == 1) != (row["decodeSeconds"] == 0):
                raise ValueError("decodeSeconds 与输出词元数不符")
            if row["totalSeconds"] + 1e-6 < row["firstTokenSeconds"] + max(
                    row["decodeSeconds"], row["draftSeconds"] + row["verifySeconds"]):
                raise ValueError("各阶段耗时超过总耗时")
            validate_stats(row)
            if (("targetCalls" in row) != ("targetCalls" in rows[0]) or
                    depth_of(row) != depth_of(rows[0])):
                raise ValueError("同一文件混用新旧统计格式")
        except ValueError as error:
            raise ValueError(f"第 {i} 题{error}") from error
    return rows


def compare(baseline, candidate):
    differences = []
    for i, (a, b) in enumerate(zip(baseline, candidate), 1):
        if a["question"] != b["question"] or a["input"] != b["input"]:
            differences.append(f"第 {i} 题题目或输入词元数不一致")
        x, y = a["tokens"], b["tokens"]
        if x != y:
            k = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            differences.append(f"第 {i} 题从第 {k+1} 个 token ID 起不一致，"
                               f"基准 {x[k:k+5]}，实际 {y[k:k+5]}")
    if differences:
        raise ValueError("\n".join(differences))


def report(rows):
    # Match the published comparisons: the one-token arithmetic question is
    # checked for correctness but contributes no continuous decode intervals.
    mode = rows[0]["mode"]
    samples = [r for r in rows if len(r["tokens"]) > 1]
    intervals = sum(len(r["tokens"]) - 1 for r in samples)
    seconds = sum(r["decodeSeconds"] for r in samples)
    if not intervals:
        print(f"{mode} 没有连续解码区间")
        return
    print(f"{mode} 合并输出 {intervals / seconds:.2f} token/s（{intervals} 个间隔，{seconds:.4f} 秒）")
    current = "targetCalls" in rows[0]
    if mode != "baseline":
        drafts = sum(r["draftSeconds"] for r in samples)
        stage = "查表阶段" if mode == "lookup" else "草稿阶段"
        print(f"{stage}合计 {drafts:.6f} 秒")
        for i in range(depth_of(rows[0])):
            p = sum(r["proposedByDepth"][i] if current else r["draftCalls"] for r in samples)
            h = sum(r["acceptedByDepth"][i] if current else r["accepted"] for r in samples)
            result = f"命中 {h}/{p}（{h/p:.1%}）" if p else "无提案"
            print(f"第 {i+1} 层{result}")
    if current:
        calls = sum(r["targetCalls"] for r in samples)
        scope = "含无提案批次"
    elif mode == "mtp":
        calls = sum(r["draftCalls"] for r in samples)
        scope = "旧版仅统计有提案批次"
    else:
        return  # The old baseline did not time target calls.
    if calls:
        elapsed = sum(r["verifySeconds"] for r in samples)
        print(f"主模型每次验证平均 {1000 * elapsed / calls:.2f} ms（{calls} 次，{scope}）")
    else:
        print("旧版未记录有提案的验证批次")


def main(args):
    ordinary = args[:1] == ["--ordinary"]
    if ordinary:
        args = args[1:]
    if len(args) != 2:
        return "用法  python3 Tests/CompareMTP.py [--ordinary] baseline.json candidate.json"
    try:
        path = args[0]
        baseline = load(path, True)
        path = args[1]
        candidate = load(path, ordinary)
        compare(baseline, candidate)
    except (OSError, ValueError, OverflowError) as error:
        return f"{path}  {error}"
    for i, row in enumerate(baseline, 1):
        print(f"第 {i} 题共 {len(row['tokens'])} 个输出 token，逐个 ID 一致。")
    for filename, rows in zip(args, (baseline, candidate)):
        if ordinary:
            print(Path(filename).name)
        report(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
