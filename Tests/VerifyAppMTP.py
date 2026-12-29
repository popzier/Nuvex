"""Check the actual app's saved MTP and plain trials, then pool only matching replies."""
import json
import math
from pathlib import Path
from statistics import mean
import sys

from CompareAnswers import differences, read_samples
from CompareMTP import load

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "Docs" / "Measurements"
sys.path.insert(0, str(ROOT / "Scripts"))
from metrics import measure


def check_depth(u):
    b, r = u.get("testDraftBatches"), u.get("testRollbacks")
    if not (isinstance(b, list) and len(b) == 4 and isinstance(r, list) and len(r) == 3 and
            all(type(n) is int and n >= 0 for n in b + r)):
        raise ValueError("无效的多步验证批次或回滚计数")
    accepted = u.get("mtpAccepted")
    proposed = sum(i*v for i, v in enumerate(b))
    if (type(u.get("mtpProposed")) is not int or proposed != u.get("mtpProposed") or
            type(accepted) is not int or not 0 <= accepted <= proposed):
        raise ValueError("多步提案与候选计数不符")
    extra = sum(b) + accepted - u["output"]
    if (extra not in ((-1,) if u["output"] == 256 else (0, 1)) or
            sum(i*v for i, v in enumerate(r, 1)) != proposed - accepted + max(0, extra) or
            any(sum(r[i:]) > sum(b[i+1:]) for i in range(3))):
        raise ValueError("多步验证、回滚与实际输出长度不符")


def verify_rows(path, expected, use_mtp, seen, multi=False):
    candidate = read_samples(path, True)
    errors = list(differences(expected, candidate))
    if errors:
        raise ValueError(f"{path.name} " + "\n".join(errors))
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"{path.name} 重复计入同一条记录")
        seen.add(row["id"])
        u = row["usage"]
        if u["cached"] or not row["note"].startswith("CPU + 权重重排 · 8 线程"):
            raise ValueError(f"{path.name} 配置不符或有提示复用")
        temp = "0.7" if path.name == "app-mtp-warm.json" else "0.0"
        if f"温度 {temp} · 种子 7319" not in row["note"]:
            raise ValueError(f"{path.name} 温度或随机种子不符")
        if (not row["id"] or row["resources"]["peakFootprint"] <= 0 or
                not all(math.isfinite(u[k]) and u[k] >= 0 for k in (
                    "firstTokenSeconds", "prefillSeconds", "decodeSeconds", "totalSeconds")) or
                not 0 < u["prefillSeconds"] <= u["firstTokenSeconds"] or
                u["totalSeconds"] + 1e-6 < u["firstTokenSeconds"] + u["decodeSeconds"] or
                (u["output"] == 1) != (u["decodeSeconds"] == 0)):
            raise ValueError(f"{path.name} 耗时或内存数据无效")
        proposed, accepted = u.get("mtpProposed"), u.get("mtpAccepted")
        if multi:
            check_depth(u)
        elif use_mtp:
            # Each proposal covers one processed token plus a possible extra
            # match. A final matched EOG can add one decision but no text.
            available = min(u["output"], 254)
            if not (type(accepted) is int and type(proposed) is int
                    and 0 <= accepted <= proposed <= available
                    and available <= accepted + proposed <= available + 1):
                raise ValueError(f"{path.name} MTP 计数异常 {accepted}/{proposed}")
        elif proposed is not None or accepted is not None:
            raise ValueError(f"{path.name} 对照组意外启用了 MTP")
    measure(path, True)
    return rows


def verify_suite(folder, suite, seen):
    control = read_samples(folder / f"app-mtp-{suite}-plain-1.json", True)
    baseline = "sim-state-code-baseline" if suite == "code" else "sim-state-single-1"
    target = load(SAVED / f"{baseline}.json", True)
    if len(control) != len(target):
        raise ValueError(f"{suite} 题目数量不符")
    for ref, app in zip(target, control):
        ids = app["usage.testTokenIDs"]
        n = app["usage.output"]
        if (app["question"] != ref["question"] or app["usage.input"] != ref["input"]
                or ref["tokens"] != ids[:n] or ids[n:] != ([248046] if n < 256 else [])):
            raise ValueError(f"{suite} 与原始独立程序生成的词元不一致")
    if suite == "writing":
        errors = list(differences(read_samples(SAVED / "sim-state-app-new-2.json", True), control))
        if errors:
            raise ValueError("与接入前 App 不一致 " + "\n".join(errors))
    print(suite, "输入", [x["usage.input"] for x in control], "可见输出", [x["usage.output"] for x in control],
          "每轮采样 ID 数", sum(len(x["usage.testTokenIDs"]) for x in control))
    speeds = []
    durations = []
    for kind in ("plain", "mtp"):
        trials = []
        for number in (1, 2, 3):
            path = folder / f"app-mtp-{suite}-{kind}-{number}.json"
            trials.append(verify_rows(path, control, kind == "mtp", seen))
        initial = [row["usage"] for row in trials[0][1:]]
        first = sum(x["output"] - 1 for x in initial) / sum(x["decodeSeconds"] for x in initial)
        print(f"{kind} 第 1 轮输出 {first:.2f} token/s，单列")
        trials = trials[1:]
        samples = [row["usage"] for run in trials for row in run[1:]]
        intervals = sum(x["output"] - 1 for x in samples)
        rate = intervals / sum(x["decodeSeconds"] for x in samples)
        prefill = sum(x["input"] for x in samples) / sum(x["prefillSeconds"] for x in samples)
        elapsed = sum(x["totalSeconds"] for x in samples) / len(trials)
        ttft = mean(x["firstTokenSeconds"] for x in samples)
        peak = mean(run[-1]["resources"]["peakFootprint"] for run in trials) / 2**20
        speeds.append(rate)
        durations.append(elapsed)
        rates = [sum(x["usage"]["output"] - 1 for x in run[1:]) /
                 sum(x["usage"]["decodeSeconds"] for x in run[1:]) for run in trials]
        print(f"{kind} 分轮 {rates[0]:.2f} / {rates[1]:.2f}，合并 {intervals} 个间隔，输出 {rate:.2f} token/s，"
              f"输入 {prefill:.2f} token/s，平均首词 {ttft:.3f} 秒，两道长题共 {elapsed:.2f} 秒，"
              f"峰值占用均值 {peak:.1f} MiB")
        if kind == "mtp":
            hits, total = [sum(x[field] for x in samples) for field in ("mtpAccepted", "mtpProposed")]
            print(f"两轮长题合计命中 {hits}/{total} ({hits/total:.2%})")
    print(f"输出速度变化 {speeds[1]/speeds[0]-1:+.2%}，两题总耗时变化 {durations[1]/durations[0]-1:+.2%}")


def verify(folder):
    seen = set()
    verify_rows(folder / "app-mtp-warm.json", read_samples(SAVED / "sim-state-app-new-chat.json", True), False, seen)
    for suite in ("code", "writing"):
        verify_suite(folder, suite, seen)
    print(f"{len(seen)} 条独立的 App 回复与对应基准逐词元一致。")


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]) if len(sys.argv) > 1 else SAVED)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        sys.exit(str(exc))
