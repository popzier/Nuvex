"""Recompute cache decisions from the saved, ordered Qwen4 expert IDs."""
from collections import Counter
import math
from pathlib import Path
import sys

from CompareMTP import HISTOGRAMS, compare, count, load
from TraceExpertRoutes import parse, SAVED

MATRIX = 4096 * 144
MIB = 1 << 20
LABELS = {"code": "编程", "chat": "写作归纳", "mixed": "混合"}
BASE = {"code": "sim-state-code-baseline", "chat": "sim-dflash-256-baseline",
        "mixed": "core-gaps/mixed-baseline-1"}
COUNTERS = ("lookups", "batches", "hits", "packs", "evictions", "occupied", "resets")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def route_inputs(task, rows):
    lines = (SAVED / "expert-routes" / f"{task}.txt").read_text().splitlines()
    parse(lines, rows)
    raw = iter(bytes.fromhex(line.split('|')[3]) for line in lines)
    return [[[next(raw) for _ in range(40)] for _ in range(r["targetCalls"])] for r in rows]


def expected(sequence, slots, groups, sizes=None, *, folded=False):
    # Replay either all three projections or just the signed ternary pairs.
    # A single-position call does not go through the fused gate and up path.
    result = Counter()
    layers, layout, threshold, matrix = (24, (2,), 4, 4096*76) if folded else (40, (2, 1), 2, MATRIX)
    for layer in range(layers):
        limit = slots*(layer+1)//layers - slots*layer//layers
        for planes in layout:
            counts, live = Counter(), {}
            tick = 0
            for batch in sequence:
                ids = batch[layer]
                if planes == 2 and len(ids) == 8:
                    continue
                if tick and tick % 32 == 0:
                    counts = Counter({k: v//2 for k, v in counts.items()})
                tick += 1
                result["batches"] += 1
                current = Counter(ids)
                counts.update(current)
                result["lookups"] += len(current)
                if sizes:
                    # Count each eligible matrix once per distinct expert.
                    # Do not estimate RAM traffic from this logical payload.
                    gate, down = {679936: (50, 66), 729088: (56, 66), 843776: (66, 74)}[sizes[layer]]
                    source = 4096 * (2 * gate if planes == 2 else down)
                    matched = sum(key in live for key in current)
                    result["original"] += len(current) * source
                    result["withCache"] += (len(current)-matched)*source + matched*planes*matrix
                pending = []
                for key in current:
                    if key in live:
                        result["hits"] += 1
                        live[key] = tick
                    elif counts[key] >= threshold:
                        pending.append(key)
                for key in sorted(pending, key=lambda k: -counts[k])[:2]:
                    if len(live) == limit:
                        stale = [k for k in live if k not in current]
                        if not stale:
                            break
                        # Slot order breaks ties after frequency and last use.
                        victim = min(stale, key=lambda k: (counts[k], live[k]))
                        if counts[key] < counts[victim] + 4:
                            break
                        live = {key if k == victim else k: v for k, v in live.items()}
                        result["evictions"] += 1
                    live[key] = tick
                    result["packs"] += 1
                    if sizes:
                        result["writes"] += planes*matrix
            result["occupied"] += len(live) * matrix * planes
    require(result["batches"] == groups, "回放批次数不符")
    return result


def validate(row, mib, pressure, trace=None, mode="drop"):
    c = row["cache"]
    n = len(row["tokens"])
    require((row["mode"], row["draftBands"], c["mib"], c["planes"], c["threshold"],
             c["pressureAt"]) == ("dynamic", 24, mib, 3, 2, pressure), "运行参数不符")
    require(all(count(c[k]) for k in (*COUNTERS, "before", "after", "bytes", "releasedAt"))
            and c["before"] and c["after"] and math.isfinite(c["releaseSeconds"])
            and c["releaseSeconds"] >= 0, "计数或释放时间无效")
    early = pressure > 0 and n > pressure
    vm = mode != "drop" and early
    require(("interruption" in row) == vm, "内存压力事件缺失或多余")
    if early and not vm:
        require(pressure <= c["releasedAt"] <= pressure+3 and c["releasedAt"] < n,
                "没有在生成途中释放缓存")
    else:
        require(c["releasedAt"] == n, "结束位置不符")
    if not mib:
        require(not c["bytes"] and not any(c[k] for k in COUNTERS), "关闭时使用了缓存")
        return
    slots = c["bytes"] // (3*MATRIX)
    require(0 < c["occupied"] <= c["bytes"] <= mib*MIB and
            0 < c["bytes"] - slots*3*MATRIX < MATRIX and mib*MIB - c["bytes"] < 3*MATRIX,
            "映射大小或容量不符")
    full = (2*row["targetCalls"] - row["verifiedBatches"][0])*40
    require((0 < c["batches"] < full if early else c["batches"] == full)
            and (vm or not c["resets"]) and c["hits"] + c["packs"] <= c["lookups"]
            and c["evictions"] < c["packs"] <= 2*c["batches"], "批次或缓存统计异常")
    if vm:
        e = row["interruption"]
        require(e["mode"] == mode and pressure <= e["at"] <= pressure+3 and
                pressure+64 <= e["resumedAt"] <= pressure+67 < n and
                type(e["intact"]) is bool and (mode != "empty" or not e["intact"]) and
                c["resets"] == int(not e["intact"]) and
                all(0 < e[k] < c[k] for k in ("batches", "lookups", "hits")) and
                0 < e["occupied"] <= c["bytes"] and
                e["restoredBytes"] == (e["occupied"] if e["intact"] else 0),
                "暂停、恢复或失效处理不符")
        require(all(count(e[k]) and e[k] > 0 for k in ("before", "after", "residentBefore", "residentAfter"))
                and all(math.isfinite(e[k]) and e[k] >= 0 for k in ("suspendSeconds", "resumeSeconds")),
                "缺少内存或时间数据")
        # The exact code paths taken before suspension must also match
        # the independent, cold-start routing replay.
        require(all(len(b[0]) > 8 for b in trace) and not e["batches"] % 80
                and not c["batches"] % 80, "暂停批次不完整")
        stop = e["batches"] // 80
        restart = stop + (full - c["batches"]) // 80
        before = expected(trace[:stop], slots, e["batches"])
        require(all(before[k] == e[k] for k in ("occupied", "hits", "lookups")), "暂停前回放不符")
        if e["intact"]:
            stats = expected(trace[:stop] + trace[restart:], slots, c["batches"])
        else:
            resumed = expected(trace[restart:], slots, c["batches"] - e["batches"])
            stats = before + resumed
            stats["occupied"] = resumed["occupied"]
            stats["resets"] = 1
        require(all(stats[k] == c[k] for k in COUNTERS), "暂停后缓存统计与回放不符")
        return
    if trace is not None:
        if early:
            require(all(len(b[0]) > 8 for b in trace) and not c["batches"] % 80, "提前释放批次不符")
            trace = trace[:c["batches"]//80]
        stats = expected(trace, slots, c["batches"])
        for k in COUNTERS:
            require(stats[k] == c[k], f"{k} 与逐层回放不符，期望 {stats[k]}，实际 {c[k]}")


def rate(rows):
    return sum(len(r["tokens"])-1 for r in rows)/sum(r["decodeSeconds"] for r in rows)


def verify(folder):
    warm = load(folder / "chat-warm.json", False)
    compare(load(SAVED / "sim-dflash-64-baseline.json", True), warm)
    for r in warm:
        validate(r, 768, 0)
    for task, label in LABELS.items():
        ordinary = load(SAVED / (BASE[task] + ".json"), True)
        reference = load(SAVED / ("core-gaps/mixed-dynamic-1.json" if task == "mixed"
                                 else f"core-engine/all-{task}-1.json"), False)
        compare(ordinary, reference)
        routes = route_inputs(task, reference) if task != "mixed" else [None]*3

        def check(name, size, pressure=0, mode="drop"):
            path = folder / f"{task}-{name}.json"
            rows = load(path, False)
            compare(ordinary, rows)
            for row, baseline, trace in zip(rows, reference, routes):
                require(all(row[k] == baseline[k] for k in HISTOGRAMS), f"{path} 验证分布不同")
                validate(row, size, pressure, trace, mode)
            return rows[1:]

        for kind, size in (("off", 0), ("on", 768)):
            a, b = (check(f"{kind}-{i}", size) for i in (1, 2))
            for x, y in zip(a, b):
                require(all(x["cache"][k] == y["cache"][k] for k in COUNTERS), "两轮缓存不一致")
            rows = a+b
            verify_ms = 1000*sum(r["verifySeconds"] for r in rows)/sum(r["targetCalls"] for r in rows)
            first = sum(r["firstTokenSeconds"] for r in rows)/len(rows)
            total = sum(r["totalSeconds"] + r["cache"]["releaseSeconds"] for r in rows)/2
            hits, lookups, packs = (sum(r["cache"][k] for r in a) for k in ("hits", "lookups", "packs"))
            print(f"| {label} | {size} | {rate(a):.2f} | {rate(b):.2f} | {rate(rows):.2f} | "
                  f"{verify_ms:.2f} | {first:.3f} | {total:.2f} | {hits}/{lookups} | {packs} |")
            if size and task != "mixed":
                lines = (SAVED / "expert-routes" / f"{task}.txt").read_text().splitlines()
                sizes, _ = parse(lines, reference)
                ledger = Counter()
                for row, trace in zip(a, routes[1:]):
                    c = row["cache"]
                    ledger.update(expected(trace, c["bytes"]//(3*MATRIX), c["batches"], sizes))
                intervals = sum(len(row["tokens"])-1 for row in a)
                print(label, "每输出间隔的原始读取、使用缓存时的读取和额外写入 MB",
                      *(round(ledger[k]/intervals/1e6, 2) for k in ("original", "withCache", "writes")))
        if task == "code":
            for size in (256, 768, 2048):
                for r in check(f"drop-{size}", size, 128):
                    c = r["cache"]
                    print(f'{size} MiB 第 {c["releasedAt"]} 词释放 {1000*c["releaseSeconds"]:.2f} ms, '
                          f'占用 {c["occupied"]/MIB:.2f}, 下降 {(c["before"]-c["after"])/MIB:.2f} MiB')
            for size in (768, 2048):
                for mode in ("volatile", "empty"):
                    for r in check(f"{mode}-{size}", size, 128, mode):
                        e = r["interruption"]
                        print(f'{size} MiB {mode} 第 {e["at"]} 词暂停 {1000*e["suspendSeconds"]:.4f} ms, '
                              f'footprint 下降 {(e["before"]-e["after"])/MIB:.2f} MiB, '
                              f'RSS 下降 {(e["residentBefore"]-e["residentAfter"])/MIB:.2f} MiB, '
                              f'第 {e["resumedAt"]} 词恢复 {1000*e["resumeSeconds"]:.4f} ms, 保留 {e["intact"]}')


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法  python3 -B Tests/VerifyExpand.py 结果目录")
    verify(Path(sys.argv[1]))
