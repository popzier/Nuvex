"""Verify fixed seven-proposal runs against greedy IDs and compare eight-row timing."""
import math
from pathlib import Path
import sys

if __package__:
    from .CompareMTP import HISTOGRAMS, compare, load
else:
    from CompareMTP import HISTOGRAMS, compare, load


SAVED = Path(__file__).resolve().parents[1] / "Docs" / "Measurements"
ROUTE = ("targetCalls", "draftCalls", "accepted", *HISTOGRAMS)


def check_time(row):
    times = row.get("verifyByWidth")
    if not isinstance(times, list) or len(times) != 8:
        raise ValueError("verifyByWidth 需要八项验证秒数")
    for width, (seconds, count) in enumerate(zip(times, row["verifiedBatches"]), 1):
        if (type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0
                or (seconds == 0) != (count == 0)):
            raise ValueError(f"第 {width} 档 verifyByWidth 耗时无效或与批数不符")
    if not math.isclose(math.fsum(times), row["verifySeconds"], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("verifyByWidth 合计与 verifySeconds 不符")


def read_run(path, reference, prior):
    try:
        rows = load(path, False)
        compare(reference, rows)
        for i, row in enumerate(rows):
            if (row["mode"] != "mtp7" or type(row.get("draftBands")) is not int
                    or row["draftBands"] != 24):
                raise ValueError(f"第 {i+1} 题需要 mtp7 和 24 个草稿词表区间")
            try:
                check_time(row)
            except ValueError as error:
                raise ValueError(f"第 {i+1} 题{error}") from error
            if prior is not None:
                for key in ROUTE:
                    if row[key] != prior[i][key]:
                        raise ValueError(f"第 {i+1} 题 {key} 与同组首轮不一致")
        return rows
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{path.name}  {error}") from error


def intervals(rows):
    return sum(len(r["tokens"]) - 1 for r in rows)


def rate(rows):
    return intervals(rows) / sum(r["decodeSeconds"] for r in rows)


def verify(folder):
    warm_ref = load(SAVED / "sim-dflash-64-baseline.json", True)
    warm = read_run(folder / "base-chat-warm.json", warm_ref, None)
    read_run(folder / "all-chat-warm.json", warm_ref, warm)
    speeds = [
        "| 任务 | 版本 | 首轮 token/s | 次轮 token/s | 合并 token/s | 提示输入 | 可见输出 | 输出间隔 | 验证输入行数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    batches = [
        "| 任务 | 版本 | 验证批数 | 验证 ms/批 | 八行批数 | 八行 ms/批 | 命中/提案 | 有效输出/批 | 200 token/s 预算 ms/批 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task, label, baseline in (("code", "编程", "sim-state-code-baseline.json"),
                                  ("chat", "写作归纳", "sim-dflash-256-baseline.json")):
        reference = load(SAVED / baseline, True)
        prior = None
        for build in ("base", "all"):
            samples, links = [], []
            for turn in (1, 2):
                path = folder / f"{build}-{task}-{turn}.json"
                rows = read_run(path, reference, prior)
                if prior is None:
                    prior = rows
                long = [r for r in rows if len(r["tokens"]) > 1]
                if not long or not sum(r["verifiedBatches"][7] for r in long):
                    raise ValueError(f"{path.name} 长答没有八行验证批次")
                samples.extend(long)
                links.append(f"[{rate(long):.2f}]({folder.name}/{path.name})")

            def total(key):
                return sum(r[key] for r in samples)

            calls, drafts, hits = (total(key) for key in ROUTE[:3])
            full = sum(r["verifiedBatches"][7] for r in samples)
            full_ms = 1000 * sum(r["verifyByWidth"][7] for r in samples) / full
            effective = intervals(samples) / calls
            visible = sum(len(r["tokens"]) for r in samples)
            speeds.append(f"| {label} | {build} | {' | '.join(links)} | {rate(samples):.2f} | "
                          f"{total('input')} | {visible} | {intervals(samples)} | {calls + drafts} |")
            batches.append(f"| {label} | {build} | {calls} | {1000 * total('verifySeconds') / calls:.2f} | "
                           f"{full} | {full_ms:.2f} | {hits}/{drafts}（{hits / drafts:.1%}） | "
                           f"{effective:.3f} | {1000 * effective / 200:.2f} |")
    return "\n".join([
        "预热及两轮正式回答的可见 ID 均与普通贪心基准一致，同组各次批数、命中和回退一致。",
        "以下合计两轮长答，排除预热与单词元算术题。合并速度按首词到末词的总间隔数除以总解码秒数。",
        "", *speeds, "", *batches, "",
        "验证输入含每批的当前词元和全部提案。八行耗时只计实际验证七个提案的批次。",
        "有效输出按可见输出间隔数除以全部验证批数。预算假设草稿及其他开销为零，每个间隔可用 5 ms。",
    ])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法  python3 -B Tests/VerifyEight.py 结果目录")
    try:
        print(verify(Path(sys.argv[1])))
    except (OSError, ValueError, OverflowError) as error:
        sys.exit(str(error))
