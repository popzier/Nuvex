"""Recompute saved timings after checking all output IDs. No weights or device needed."""
import json
from pathlib import Path
import sys
from statistics import median

from CompareAnswers import differences, read_samples
from CompareMTP import compare, load

directory = Path(__file__).resolve().parents[1] / "Docs" / "Measurements"
sys.path.insert(0, str(directory.parents[1] / "Scripts"))
from metrics import measure


def check_runner(control, names, mode):
    seconds = steps = verify = calls = hits = proposals = 0
    rates = []
    for name in names:
        rows = load(directory / f"sim-state-{name}.json", mode == "baseline")
        compare(control, rows)
        if rows[0]["mode"] != mode:
            raise ValueError(f"{name} 应为 {mode}，实际为 {rows[0]['mode']}")
        n = sum(len(r["tokens"]) - 1 for r in rows[1:])
        elapsed = sum(r["decodeSeconds"] for r in rows[1:])
        if n <= 0 or elapsed <= 0:
            raise ValueError(f"{name} 缺少连续解码计时")
        rates.append(f"{n/elapsed:.2f}")
        seconds += elapsed
        steps += n
        for row in rows[1:]:
            calls += row["targetCalls"]
            verify += row["verifySeconds"]
            hits += row["accepted"]
            proposals += row["draftCalls"]
    print(" ".join(names), " / ".join(rates), f"合并 {steps/seconds:.2f} token/s",
          f"共 {steps} 个间隔，主模型 {calls} 次，平均验证 {1000*verify/calls:.2f} ms/次",
          f"提案命中 {hits}/{proposals}" if proposals else "")
    return steps / seconds, seconds / calls


def check_crossovers(groups):
    ordinary = groups["baseline"][0]
    for name in ("mtp", "dflash1"):
        speed, seconds_per_call = groups[name]
        print(f"{name} 相对普通解码 {100*(speed/ordinary - 1):+.2f}%，每次主模型调用"
              f"实际完成 {speed*seconds_per_call:.3f} 个连续输出间隔，"
              f"与普通速度持平需 {ordinary*seconds_per_call:.3f} 个")


def verify_runners():
    control = load(directory / "sim-dflash-256-baseline.json", True)
    groups = {}
    for variant in ("prev", "gdn", "experts", "control", "single", "dfbase", "df", "next",
                    "plain", "quick", "draft"):
        mode = {"df": "dflash1", "dfbase": "dflash1", "next": "mtp",
                "quick": "mtp", "draft": "dflash1"}.get(variant, "baseline")
        result = check_runner(control, [f"{variant}-{n}" for n in (1, 2)], mode)
        if variant in ("plain", "quick", "draft"):
            groups[mode] = result
    check_crossovers(groups)


def verify_app():
    speeds = []
    for version in ("old", "new"):
        warm = []
        resources = []
        for n in ((1, 2, 3, 4, "chat") if version == "new" else (1, 2, 3, 4)):
            ref = "chat" if n == "chat" else "2"
            baseline = read_samples(directory / f"sim-fusion-app-{ref}.json", True)
            path = directory / f"sim-state-app-{version}-{n}.json"
            candidate = read_samples(path, True)
            errors = list(differences(baseline, candidate))
            if errors:
                raise ValueError(f"App {version}-{n} " + "\n".join(errors))
            count = sum(len(m["usage.testTokenIDs"]) for m in candidate)
            _, row = measure(path, True)
            print(f"App {version}-{n} 全部 {count} 个采样 ID 和回答一致，输出 {row[3]:.2f} token/s")
            if n in (2, 3, 4):
                warm.append(row)
                resources.append(json.loads(path.read_text(encoding="utf-8"))[-1]["resources"])
        speeds.append(median(row[3] for row in warm))
        print(f"App {version} 第 2 至 4 轮中位数，输入 {median(row[0] for row in warm):.2f}，"
              f"输出 {speeds[-1]:.2f} token/s，"
              f"峰值占用 {median(r['peakFootprint'] for r in resources) / 2**20:.2f} MiB")
    print(f"App 输出速度变化 {100 * (speeds[1] / speeds[0] - 1):+.2f}%")


def verify_code():
    control = load(directory / "sim-state-code-baseline.json", True)
    if ("Swift" not in control[1]["question"] or "Python" not in control[2]["question"]
            or [len(row["tokens"]) for row in control] != [1, 256, 256]
            or [row["input"] for row in control] != [38, 61, 62]):
        raise ValueError("编程组题目或输入输出长度不符")
    for variant, mode in (("baseline", "baseline"), ("mtp", "mtp"),
                          ("pair-baseline", "baseline"), ("pair", "mtp"),
                          ("dfbase", "baseline"), ("dflash", "dflash1"),
                          ("mtp2", "mtp2"), ("mtp3", "mtp3")):
        check_runner(control, [f"code-{variant}"], mode)
    groups = {}
    for variant, mode in (("plain", "baseline"), ("quick", "mtp"), ("df", "dflash1")):
        first = "dflash" if variant == "df" else variant
        groups[mode] = check_runner(control, [f"code-{first}", f"code-{variant}2"], mode)
    check_crossovers(groups)
    for depth in (2, 3, 7):
        check_runner(control, [f"code-depth{depth}"], f"dflash{depth}")


def verify_release():
    samples = []
    for n in range(1, 4):
        path = directory / f"sim-state-release-{n}.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        for key, mode in (("initialReply", "repack"), ("recoveryReply", "cpu")):
            row = result[key]
            if (row["mode"] != mode or row["answer"] != "5" or row["inputTokens"] != 38
                    or row["outputTokens"] != 1 or row["tokenIDsIncludingEOG"] != [20, 248046]):
                raise ValueError(f"第 {n} 轮释放前后结果异常")
        before, after = [result[k]["phys_footprint"] / 2**20 for k in ("beforeRelease", "after100ms")]
        elapsed = result["releaseAndUnloadMs"]
        recovery = result["recoveryReply"]["firstTokenSeconds"]
        if not (result["simulatedMemoryWarning"] and 0 < after < before and elapsed > 0 and recovery > 0):
            raise ValueError(f"第 {n} 轮释放记录异常")
        samples.append((elapsed, before, after, recovery))
        print(f"第 {n} 轮卸载 {elapsed:.2f} ms，{before:.1f} → {after:.1f} MiB，恢复首词 {recovery:.3f} 秒")
    print("卸载时间、释放前后占用、恢复首词各列中位数", *(round(median(xs), 3) for xs in zip(*samples)))


if __name__ == "__main__":
    try:
        verify_runners()
        if "--runners-only" not in sys.argv:
            verify_app()
            verify_code()
            verify_release()
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
