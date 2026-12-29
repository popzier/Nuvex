"""Confirm full-target IDs and real draft band use before measuring output."""
from pathlib import Path
from statistics import mean, median
import json
import sys

import CompareMTP
from CompareAnswers import read_samples
from VerifyAppMTP import verify_rows

ROOT = Path(__file__).resolve().parents[1] / "Docs/Measurements"


def check_app(path, seen):
    suite, kind, index = path.stem.split("-")
    if suite not in ("code", "writing") or kind not in ("full", "bands") or index not in ("1", "2", "3", "4"):
        raise ValueError(f"意外的测试文件名 {path.name}")
    control = read_samples(ROOT / f"rows-app/app-mtp-{suite}-plain-1.json", True)
    rows = verify_rows(path, control, True, seen)
    expected = 60 if kind == "full" else 24
    for row in rows:
        u = row["usage"]
        if not u["mtpProposed"] or u.get("testDraftBands") != expected:
            raise ValueError(f"{path.name} 未实际执行要求的草稿投影")
    return [r["usage"] for r in rows if r["usage"]["output"] > 1]


def rate(samples):
    return sum(u["output"]-1 for u in samples) / sum(u["decodeSeconds"] for u in samples)


def verify(folder):
    seen = set()
    verify_rows(folder / "app-mtp-warm.json", read_samples(ROOT / "sim-state-app-new-chat.json", True), False, seen)
    lines = [
        "| 任务 | MTP 草稿 | 第一轮 | 第二轮 | 第三轮 | 第四轮 | 合并输出 token/s | 单轮中位数 | 输入 token/s | 命中 | 首词秒 | 两题总秒 | 峰值 MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for suite, name in (("code", "编程"), ("writing", "写作归纳")):
        for mode, label in (("full", "完整"), ("bands", "动态")):
            links, samples, peak, rates = [], [], [], []
            previous = None
            for trial in (1, 2, 3, 4):
                path = folder / f"{suite}-{mode}-{trial}.json"
                cur = check_app(path, seen)
                stats = [(x["mtpProposed"], x["mtpAccepted"]) for x in cur]
                if previous is not None and previous != stats:
                    raise ValueError(f"{path.name} 同一模式的预测统计发生变化")
                previous = stats
                samples.extend(cur)
                rates.append(rate(cur))
                links.append(f"[{rates[-1]:.2f}]({folder.name}/{path.name})")
                peak.append(json.loads(path.read_text())[-1]["resources"]["peakFootprint"]/2**20)
            def total(key):
                return sum(u[key] for u in samples)
            speed = total("input") / total("prefillSeconds")
            lines.append(f"| {name} | {label} | {' | '.join(links)} | {rate(samples):.2f} | {median(rates):.2f} | "
                         f"{speed:.2f} | {total('mtpAccepted')}/{total('mtpProposed')} | "
                         f"{mean(u['firstTokenSeconds'] for u in samples):.3f} | "
                         f"{total('totalSeconds')/len(rates):.2f} | {mean(peak):.1f} |")
    if len(seen) != 51:
        raise ValueError("缺少 App 记录")
    lines += ["", "## 额外语言测试", "",
              "| 多语言测试 | 第一轮 | 第二轮 | 第三轮 | 第四轮 | 合并输出 token/s | 单轮中位数 | 提案命中 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    control = CompareMTP.load(folder / "lang-base.json", True)
    questions = [
        "日本語で、雨の日に古い図書館の中で小さな猫を見つける物語を、会話を交えて書いてください。",
        "اكتب قصة قصيرة عن رحلة بالقطار بين مدينتين، ثم ترجمها إلى الإسبانية. استخدم جملًا قصيرة.",
    ]
    if ([r["question"] for r in control[1:]] != questions or control[0]["tokens"] != [20] or
            any(not 1 < len(r["tokens"]) <= 128 for r in control[1:])):
        raise ValueError("多语言测试题目、算术回答或输出长度不符")
    for mode, label, bands in (("base", "普通", 0), ("full", "完整草稿", 0), ("bands", "动态草稿", 24)):
        long, links, rates = [], [], []
        previous = None
        for suffix in (("",) if mode == "base" else ("", "-2", "-3", "-4")):
            path = folder / f"lang-{mode}{suffix}.json"
            rows = CompareMTP.load(path, mode == "base")
            CompareMTP.compare(control, rows)
            if any(r.get("draftBands") != bands or r["mode"] != ("baseline" if mode == "base" else "mtp") for r in rows):
                raise ValueError(f"{path.name} 投影模式不符")
            cur = rows[1:]
            if mode != "base" and any(r["draftCalls"] <= 0 or r["verifiedBatches"][1] <= 0 for r in cur):
                raise ValueError(f"{path.name} 未实际执行双行验证")
            stats = [(r["draftCalls"], r["accepted"]) for r in cur]
            if previous is not None and previous != stats:
                raise ValueError(f"{path.name} 同一模式的预测统计发生变化")
            previous = stats
            value = sum(len(r["tokens"])-1 for r in cur)/sum(r["decodeSeconds"] for r in cur)
            rates.append(value)
            links.append(f"[{value:.2f}]({folder.name}/{path.name})")
            long.extend(cur)
        if mode == "base":
            links.extend(["—"] * 3)
        speed = sum(len(r["tokens"])-1 for r in long)/sum(r["decodeSeconds"] for r in long)
        hit = sum(r["accepted"] for r in long)
        calls = sum(r["draftCalls"] for r in long)
        ratio = f"{hit}/{calls}" if calls else "—"
        typical = f"{median(rates):.2f}" if len(rates) > 1 else "—"
        lines.append(f"| {label} | {' | '.join(links)} | {speed:.2f} | {typical} | {ratio} |")
    return "\n".join(lines)


def sweep(folder):
    lines = [
        "| 任务 | 普通区间数 | 第一轮 | 第二轮 | 输出 token/s | 预测毫秒 | 验证毫秒 | 命中数 / 提案数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for suite, label, file in (("chat", "写作归纳", "sim-dflash-256-baseline.json"),
                               ("code", "编程", "sim-state-code-baseline.json")):
        control = CompareMTP.load(ROOT / file, True)
        trials = [(str(n or 60), [f"{order}-{n}-{suite}" for order in ("head", "rev")]) for n in (0, 16, 24)]
        if suite == "chat":
            trials = [("上版 60", ["baseline-1", "baseline-2"]),
                      ("只改内核 60", ["fastbin-1", "fastbin-2"])] + trials
        for name, paths in trials:
            samples, links = [], []
            for trial in paths:
                path = folder / f"{trial}.json"
                rows = CompareMTP.load(path, False)
                CompareMTP.compare(control, rows)
                if rows[0]["mode"] != "mtp" or any(not r["draftCalls"] for r in rows[1:]):
                    raise ValueError(f"{path.name} 并非单步 MTP")
                speed = sum(len(r["tokens"])-1 for r in rows[1:]) / sum(r["decodeSeconds"] for r in rows[1:])
                links.append(f"[{speed:.2f}]({folder.name}/{path.name})")
                samples.extend(rows[1:])
            def total(key):
                return sum(r[key] for r in samples)
            speed = sum(len(r["tokens"])-1 for r in samples) / total("decodeSeconds")
            draft = total("draftSeconds") * 1000 / total("draftCalls")
            verify_ms = total("verifySeconds") * 1000 / total("targetCalls")
            lines.append(f"| {label} | {name} | {' | '.join(links)} | {speed:.2f} | {draft:.2f} | "
                         f"{verify_ms:.2f} | {total('accepted')}/{total('draftCalls')} |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--trial":
        check_app(Path(sys.argv[2]), set())
        print("实际草稿区间、回答和采样 ID 已核对。")
    elif len(sys.argv) == 3 and sys.argv[1] == "--sweep":
        print(sweep(Path(sys.argv[2])))
    elif len(sys.argv) == 2:
        print(verify(Path(sys.argv[1])))
    else:
        sys.exit("用法  python3 -B Tests/VerifyDraftHead.py <数据目录>")
