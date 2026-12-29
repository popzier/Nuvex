"""Compare the isolated worker experiment with the previous depth build."""
from pathlib import Path
import sys

from CompareMTP import HISTOGRAMS, compare, load
from CompareAnswers import read_samples
from VerifyCore import SAVED, trace
from VerifyRowKernels import verify_apps, verify_target


def check_answer(row, app):
    # The App trace may contain an end marker after the last visible token.
    n = app["usage.output"]
    if (row["question"] != app["question"] or row["input"] != app["usage.input"]
            or len(row["tokens"]) != n or row["tokens"] != app["usage.testTokenIDs"][:n]):
        raise ValueError("独立引擎与 App 的问题、输入长度或可见输出 ID 不一致")
    return n


def verify_pairs(folder, app):
    print(verify_apps(app, dynamic=True, multi=True, both=True))
    samples = tokens = 0
    for build, installed in (("base", "prior"), ("all", "rows")):
        for suite, task in (("code", "code"), ("chat", "writing")):
            for turn in (1, 2):
                engine = load(folder / f"{build}-{suite}-{turn}.json", False)
                path = app / f"{installed}-{task}-{turn}.json"
                rows = read_samples(path, True)
                if len(engine) != len(rows):
                    raise ValueError(f"{path} 题数不一致")
                for row, sample in zip(engine, rows):
                    tokens += check_answer(row, sample)
                    samples += 1
    print(f"独立引擎与 App 逐题一致，共 {samples} 对回答，每端 {tokens} 个可见输出 token。")


def verify(folder):
    print(verify_target(folder, multi=True))
    for tag in ("base", "all"):
        warm = load(folder / f"{tag}-chat-warm.json", False)
        compare(load(SAVED / "sim-dflash-64-baseline.json", True), warm)
    baseline = load(SAVED / "sim-state-code-baseline.json", True)
    data = []
    for tag in ("prior", "team"):
        run = load(folder / f"{tag}.json", False)
        compare(baseline, run)
        if any(r["mode"] != "mtp3" or r["draftBands"] != 24 for r in run):
            raise ValueError("验证图需要固定三个候选及 24 个区间")
        shape, times, coverage = trace(folder / f"{tag}.txt", team_shape=data[0][0] if data else None)
        if coverage != (704, 960):
            raise ValueError(f"投影或循环层计数异常 {coverage}")
        chart = [[r[key] for key in HISTOGRAMS] for r in run]
        if data and chart != data[0][2]:
            raise ValueError("主模型验证批次或回退变化")
        data.append((shape, times, chart))
    before, after = (row[1] for row in data)
    if not after["groups"]:
        raise ValueError("未观察到融合组")
    print(f'每图记录 {after["dispatches"]} 次调度、{after["groups"]} 组合并和 {after["phase"]} 次分散计数同步。')
    print("| 验证图，毫秒 | 原版 | 实验版 |\n| --- | ---: | ---: |")
    for label, key in (("Q4_K", "q4_K"), ("Q8_0", "q8_0"), ("Q5_K", "q5_K"),
                       ("BF16", "bf16"), ("FP32", "f32"), ("专家", "experts"),
                       ("循环层", "delta"), ("其他", "other"), ("全部", "all"),
                       ("含末尾等待", "wait"), ("整图中位数", "median")):
        print(f"| {label} | {before[key]:.3f} | {after[key]:.3f} |")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("用法  python3 -B Tests/VerifyTeam.py 引擎记录目录 [App 记录目录]")
    verify(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        verify_pairs(Path(sys.argv[1]), Path(sys.argv[2]))
