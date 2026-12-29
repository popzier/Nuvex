"""Verify identical Qwen4 continuations before aggregating the simulator runs."""
from pathlib import Path
from statistics import mean
import sys

import CompareMTP


def rate(rows):
    return sum(len(row["tokens"]) - 1 for row in rows) / sum(row["decodeSeconds"] for row in rows)


def verify(folder):
    root = Path(__file__).resolve().parents[1] / "Docs/Measurements"
    reference = CompareMTP.load(root / "sim-dflash-256-baseline.json", True)
    lines = [
        "| 版本 | 解码 | 正序 | 逆序 | 合并输出 token/s | 首词秒 | 两题总秒 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, label in (("baseline", "普通"), ("mtp", "MTP")):
        plan = None
        for name, version in (("base", "上一版"), ("fast", "新版"), ("duo", "新版 + Q4_K 新排布")):
            samples, links = [], []
            for order in ("run", "rev"):
                path = folder / f"{order}-{name}-{mode}.json"
                rows = CompareMTP.load(path, mode == "baseline")
                CompareMTP.compare(reference, rows)
                if rows[0]["mode"] != mode:
                    raise ValueError(f"{path} 实际模式不符")
                route = [(r["targetCalls"], r["draftCalls"], r["accepted"], r["verifiedBatches"]) for r in rows]
                if plan is None:
                    plan = route
                if route != plan:
                    raise ValueError(f"{path} 主模型调用或预测命中不一致")
                long = [r for r in rows if len(r["tokens"]) > 1]
                samples.extend(long)
                links.append(f"[{rate(long):.2f}]({folder.name}/{path.name})")
            first = mean(r["firstTokenSeconds"] for r in samples)
            total = sum(r["totalSeconds"] for r in samples) / 2
            lines.append(f"| {version} | {label} | {' | '.join(links)} | {rate(samples):.2f} | {first:.3f} | {total:.2f} |")
    return "\n".join(lines)


def verify_target(folder, multi=False):
    root = Path(__file__).resolve().parents[1] / "Docs/Measurements"
    lines = [
        "| 任务 | 版本 | 第一轮 | 第二轮 | 合并输出 token/s | 预测毫秒 | 验证毫秒 | 提案命中 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task, label, control in (("code", "编程", "sim-state-code-baseline.json"),
                                 ("chat", "写作归纳", "sim-dflash-256-baseline.json")):
        reference = CompareMTP.load(root / control, True)
        plan = None
        for prefix, version in (("base", "上一版"), ("all", "新版")):
            samples, links = [], []
            for order in (1, 2):
                path = folder / f"{prefix}-{task}-{order}.json"
                rows = CompareMTP.load(path, False)
                CompareMTP.compare(reference, rows)
                mode = "dynamic" if multi else "mtp"
                if any(r["mode"] != mode or r["draftBands"] != 24 or
                       not r["verifiedBatches"][1] for r in rows):
                    raise ValueError(f"{path} 需要实际运行动态词表和指定验证方式")
                if multi and task == "code" and not all(r["verifiedBatches"][3] for r in rows[1:]):
                    raise ValueError(f"{path} 编程题未覆盖三步预测")
                route = [(r["targetCalls"], r["draftCalls"], r["accepted"],
                          *(r[key] for key in CompareMTP.HISTOGRAMS)) for r in rows]
                if plan is None:
                    plan = route
                if route != plan:
                    raise ValueError(f"{path} 主模型调用或预测命中不一致")
                samples.extend(rows[1:])
                links.append(f"[{rate(rows[1:]):.2f}]({folder.name}/{path.name})")
            def total(key):
                return sum(r[key] for r in samples)
            draft = 1000 * total("draftSeconds") / total("draftCalls")
            target = 1000 * total("verifySeconds") / total("targetCalls")
            lines.append(f"| {label} | {version} | {' | '.join(links)} | {rate(samples):.2f} | "
                         f"{draft:.2f} | {target:.2f} | {total('accepted')}/{total('draftCalls')} |")
    return "\n".join(lines)


def verify_apps(folder, dynamic=False, multi=False, both=False, different_depths=False):
    from VerifyAppMTP import read_samples, verify_rows
    root = Path(__file__).resolve().parents[1] / "Docs/Measurements"
    order = ["prior 1", "rows 1", "rows 2", "prior 2"]
    versions = (folder / "versions.txt").read_text(encoding="utf-8").splitlines()
    if len(versions) != 4 or [v.rsplit(" ", 1)[0] for v in versions] != order:
        raise ValueError("App 测试顺序不符")
    a, b, c, d = [v.split()[-1] for v in versions]
    if a != d or b != c or a == b or not all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in (a, b)):
        raise ValueError("两版 App 校验值不符")
    seen = set()
    lines = [
        "| MTP 任务 | 版本 | 第 1 轮 | 第 2 轮 | 合并输出 token/s | 首词秒 | 两题总秒 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if dynamic:
        lines[0] += " 输入 token/s | 草稿命中 |"
        lines[1] += " ---: | ---: |"
    for task, label in (("code", "编程"), ("writing", "写作归纳")):
        control = read_samples(root / f"mapped-app/app-mtp-{task}-plain-1.json", True)
        plan = None
        for name, version in (("prior", "上一版"), ("rows", "新版")):
            samples, links = [], []
            if multi and (not both or different_depths):
                plan = None
            for index in (1, 2):
                path = folder / f"{name}-{task}-{index}.json"
                rows = verify_rows(path, control, True, seen, multi=both or (multi and name == "rows"))
                for row in rows:
                    bands = row["usage"].get("testDraftBands")
                    if (dynamic and bands != 24) or (not dynamic and bands not in (None, 60)):
                        raise ValueError(f"{path} 实际草稿词表范围不符")
                long = [r["usage"] for r in rows if r["usage"]["output"] > 1]
                choices = [(u["mtpProposed"], u["mtpAccepted"]) for u in long]
                if both or (multi and name == "rows"):
                    if task == "code" and not any(u["testDraftBatches"][3] for u in long):
                        raise ValueError("编程组未执行三步预测")
                    choices.extend((u["testDraftBatches"], u["testRollbacks"]) for u in long)
                if plan is None:
                    plan = choices
                if choices != plan:
                    raise ValueError(f"{path} 预测数或命中数不符")
                samples.extend(long)
                links.append(f"[{app_rate(long):.2f}]({folder.name}/{path.name})")
            first = mean(u["firstTokenSeconds"] for u in samples)
            total = sum(u["totalSeconds"] for u in samples) / 2
            lines.append(f"| {label} | {version} | {' | '.join(links)} | {app_rate(samples):.2f} | {first:.3f} | {total:.2f} |")
            if dynamic:
                prefill = sum(u["input"] for u in samples) / sum(u["prefillSeconds"] for u in samples)
                accepted = sum(u["mtpAccepted"] for u in samples)
                proposed = sum(u["mtpProposed"] for u in samples)
                lines[-1] += f" {prefill:.2f} | {accepted}/{proposed} |"
    return "\n".join(lines)


def app_rate(rows):
    return sum(u["output"] - 1 for u in rows) / sum(u["decodeSeconds"] for u in rows)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--app-lift":
        print(verify_apps(Path(sys.argv[2]), dynamic=True, multi=True, both=True, different_depths=True))
    elif len(sys.argv) == 3 and sys.argv[1] == "--app-depth-kernels":
        print(verify_apps(Path(sys.argv[2]), dynamic=True, multi=True, both=True))
    elif len(sys.argv) == 3 and sys.argv[1] in ("--app", "--app-dynamic", "--app-depth"):
        print(verify_apps(Path(sys.argv[2]), sys.argv[1] != "--app", sys.argv[1] == "--app-depth"))
    elif len(sys.argv) == 3 and sys.argv[1] in ("--target", "--target-depth"):
        print(verify_target(Path(sys.argv[2]), multi=sys.argv[1] == "--target-depth"))
    elif len(sys.argv) == 2:
        print(verify(Path(sys.argv[1])))
    else:
        sys.exit("用法  python3 -B Tests/VerifyRowKernels.py [--app|--app-dynamic|--app-depth|--app-depth-kernels|--app-lift|--target|--target-depth] <数据目录>")
