"""Validate the two-bit IQ1_S comparison on the previous model's saved routes."""
from pathlib import Path
import json
import math
import sys

from CompareMTP import HISTOGRAMS, compare, count, load
from TraceExpertRoutes import parse
from VerifyExpand import BASE, COUNTERS, MIB, SAVED, expected, rate, require, route_inputs

LAYERS = 24
SLOT = 2*4096*76
BUDGET = 256


def budget(folder, task):
    """Logical main-model payload, not physical DRAM or file traffic."""
    weights = json.loads((folder/"weights.json").read_text())
    dense = weights["dense_bytes"]
    require(sum(weights["dense_breakdown_bytes"].values()) == dense == 1569460736,
            "主模型稠密权重总量不符")
    intervals = calls = proposals = payload = 0
    seconds = draft = 0.0
    lines = (SAVED/f"expert-routes/{task}.txt").read_text().splitlines()
    for turn in (1,2):
        rows = load(folder/f"all-{task}-{turn}.json", False)
        sizes, routes = parse(lines,rows)
        require(sum(sizes)*256 == weights["all_routed_bytes"], "专家权重总量不符")
        for row, batches in zip(rows[1:],routes[1:]):
            intervals += len(row["tokens"])-1
            calls += row["targetCalls"]
            proposals += row["draftCalls"]
            draft += row["draftSeconds"]
            seconds += row["verifySeconds"]
            # The trace reader already deduplicated experts within each layer.
            payload += sum(len(ids)*size for batch in batches for ids,size in zip(batch,sizes))
    available = intervals/200 - draft
    require(available > 0 and calls > 0 and proposals > 0, "草稿已用完当前时间预算")
    logical = calls*dense + payload
    return (dense*calls/intervals/1e6, payload/intervals/1e6, logical/seconds/1e9,
            logical/available/1e9, 1000*available/calls)


def replay(trace, slots):
    return expected(trace, slots, len(trace)*LAYERS, folded=True)


def validate(row, mode, trace=None, pressure=None):
    require(row["mode"] == "dynamic" and row["draftBands"] == 24, "预测配置不符")
    if mode == "base":
        require("cache" not in row and not pressure, "旧版不应启用缓存")
        return
    c = row["cache"]
    budget = BUDGET if mode == "fold" else 0
    require((c["mib"], c["planes"], c["threshold"], c["pressureAt"]) ==
            (budget, 1, 4, 128 if pressure else 0), "容量、投影或准入策略不符")
    require(all(count(c[k]) for k in (*COUNTERS, "before", "after", "bytes", "releasedAt"))
            and c["before"] and c["after"] and math.isfinite(c["releaseSeconds"])
            and c["releaseSeconds"] >= 0, "缓存统计或释放时间无效")
    n = len(row["tokens"])
    early = bool(pressure and n > 128)
    remove = early and pressure == "drop"
    clear = early and pressure == "empty"
    require(("interruption" in row) == clear and
            (128 <= c["releasedAt"] <= 131 < n if remove else c["releasedAt"] == n), "回收位置错误")
    if not budget:
        require(not c["bytes"] and not any(c[k] for k in COUNTERS), "关闭时仍有缓存记录")
        return
    slots = c["bytes"] // SLOT
    require(0 <= c["occupied"] <= slots*SLOT < c["bytes"] <= budget*MIB < c["bytes"]+SLOT
            and c["occupied"] % SLOT == 0 and c["resets"] == int(clear)
            and c["hits"] + c["packs"] <= c["lookups"] and c["evictions"] <= c["packs"] <= 2*c["batches"],
            "容量或计数错误")
    total = row["targetCalls"] - row["verifiedBatches"][0]
    require(c["batches"] % LAYERS == 0 and
            (0 < c["batches"] < LAYERS*total if early else c["batches"] == LAYERS*total), "缓存层数不符")
    if trace is None:
        require(not pressure, "压力测试缺少路由")
        return
    # Exactly one route for each target call. A single input never reaches
    # the gate-pair path, including a final call with no proposal.
    trace = [b for b in trace if len(b[0]) > 8]
    require(len(trace) == total, "实际验证批次与路由不匹配")
    charged = c["batches"]//LAYERS
    if clear:
        e = row["interruption"]
        require(e["mode"] == "empty" and e["intact"] is False and e["restoredBytes"] == 0 and
                128 <= e["at"] <= 131 and 192 <= e["resumedAt"] <= 195 < n and
                0 < e["batches"] < c["batches"] and e["batches"] % LAYERS == 0, "内存回收状态错误")
        require(all(count(e[k]) and e[k] > 0 for k in ("before", "after", "residentBefore", "residentAfter"))
                and all(math.isfinite(e[k]) and e[k] >= 0 for k in ("suspendSeconds", "resumeSeconds")),
                "缺少内存和时间数据")
        stop = e["batches"]//LAYERS
        head = replay(trace[:stop], slots)
        require(all(e[k] == head[k] for k in ("batches","hits","lookups","occupied")), "暂停前计数不符")
        tail = replay(trace[stop+total-charged:], slots)
        answer = head + tail
        answer["resets"] = 1
        answer["occupied"] = tail["occupied"]
    else:
        answer = replay(trace[:charged], slots)
    require(all(answer[k] == c[k] for k in COUNTERS), "与逐批逐层路由回放不符")


def verify(folder):
    for mode in ("base","fold"):
        rows = load(folder/f"{mode}-chat-warm.json", False)
        compare(load(SAVED/"sim-dflash-64-baseline.json", True), rows)
        for r in rows:
            validate(r, mode)
    print("| 长答 | 版本 | 首轮 | 次轮 | 合并输出 token/s | 验证 ms/批 | 两题总秒 | 命中/查询 | 新转换 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    events = []
    for task, label in (("code","编程"), ("chat","写作归纳")):
        ref = load(SAVED/f"{BASE[task]}.json", True)
        prior = load(SAVED/f"team-engine/all-{task}-1.json", False)
        routes = route_inputs(task, prior)
        def check(mode, turn, pressure=None):
            path = folder/f"{mode}-{task}-{turn}.json"
            rows = load(path, False)
            compare(ref, rows)
            require(len(rows) == len(prior) == len(routes) == 3, "题数不符")
            for row, old, seq in zip(rows, prior, routes):
                require(all(row[k] == old[k] for k in HISTOGRAMS), f"{path} 预测或回退分布不符")
                validate(row, mode, seq, pressure)
            return [r for r in rows if len(r["tokens"]) > 1]
        for mode, desc in (("base","上版"), ("all","新内核"), ("fold","新内核与缓存")):
            rows, links = [], []
            for turn in (1,2):
                batch = check(mode,turn)
                links.append(f"[{rate(batch):.2f}]({folder.name}/{mode}-{task}-{turn}.json)")
                rows += batch
            def total(k):
                return sum(r[k] for r in rows)
            ms = total("verifySeconds")*1000/total("targetCalls")
            hits, lookups, packs = (sum(r.get("cache",{}).get(k,0) for r in rows[:2])
                                    for k in ("hits","lookups","packs"))
            cache = f"{hits}/{lookups} | {packs}" if lookups else "— | —"
            print(f"| {label} | {desc} | {' | '.join(links)} | {rate(rows):.2f} | {ms:.2f} | "
                  f"{total('totalSeconds')/2:.2f} | {cache} |")
        if task == "code":
            for action in ("drop","empty"):
                for row in check("fold",action,action):
                    c = row["cache"]
                    e = row.get("interruption",c)
                    events.append(f"{action} 第 {e.get('at', c['releasedAt'])} 词，"
                                  f"实际占用 {e['occupied']/MIB:.2f} MiB，"
                                  f"耗时 {1000*e.get('suspendSeconds', c['releaseSeconds']):.3f} ms，"
                                  f"footprint 下降 {(e['before']-e['after'])/MIB:.2f} MiB")
    print(*events, sep="\n")
    print("| 新内核 | 稠密 MB/间隔 | 专家 MB/间隔 | 实测验证折算 GB/s | 目标折算 GB/s | 验证预算 ms/批 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for task, label in (("code","编程"), ("chat","写作归纳")):
        print(f"| {label} | " + " | ".join(f"{v:.2f}" for v in budget(folder, task)) + " |")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("用法  python3 -B Tests/VerifyFold.py 引擎记录目录 [App 记录目录]")
    verify(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        from VerifyTeam import verify_pairs
        verify_pairs(Path(sys.argv[1]), Path(sys.argv[2]))
