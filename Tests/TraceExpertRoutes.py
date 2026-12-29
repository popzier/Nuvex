"""Validate main-model routes and estimate bounded cache misses, never physical I/O."""
from pathlib import Path
import sys

import CompareMTP

SAVED = Path(__file__).resolve().parents[1] / "Docs" / "Measurements"
EXPERT_BYTES = 7_398_752_256
LAYERS = 40


def parse(lines, rows):
    lines = iter(lines)
    sizes = [0] * LAYERS
    questions = []
    for row in rows:
        hist = [0] * 4
        batches = []
        for _ in range(row["targetCalls"]):
            batch = []
            width = None
            for layer in range(LAYERS):
                fields = next(lines, "").strip().split("|")
                if len(fields) != 4 or fields[:2] != ["EXPERT", str(layer)]:
                    raise ValueError(f"主模型路由缺失或乱序，期待第 {layer} 层")
                size = int(fields[2])
                if size <= 0 or sizes[layer] not in (0, size):
                    raise ValueError("每个专家的字节数发生变化")
                sizes[layer] = size
                ids = bytes.fromhex(fields[3])
                if len(ids) not in (8, 16, 24, 32) or width not in (None, len(ids)):
                    raise ValueError("同一验证批次的专家数量不符")
                width = len(ids)
                if any(len(set(ids[i:i+8])) != 8 for i in range(0, width, 8)):
                    raise ValueError("同一行内有重复专家")
                batch.append(list(dict.fromkeys(ids)))
            hist[width // 8 - 1] += 1
            batches.append(batch)
        if hist != row["verifiedBatches"]:
            raise ValueError("主模型验证批次与路由行数不符")
        questions.append(batches)
    if next(lines, None) is not None or 256 * sum(sizes) != EXPERT_BYTES:
        raise ValueError("额外的路由记录或 Qwen4 专家权重大小不符")
    return sizes, questions


def report(folder, task):
    from CacheReplay import replay
    rows = CompareMTP.load(folder / f"{task}.json", False)
    original = CompareMTP.load(SAVED / f"compute-engine/all-{task}-1.json", False)
    CompareMTP.compare(original, rows)
    for prior, current in zip(original, rows):
        if current["mode"] != "dynamic" or current["draftBands"] != 24 or any(
                prior[k] != current[k] for k in CompareMTP.HISTOGRAMS):
            raise ValueError("主模型验证路径与速度对照不一致")
    with (folder / f"{task}.txt").open(encoding="utf-8") as log:
        sizes, data = parse(log, rows)
    # Exclude the one-token arithmetic control. Include all scored positions,
    # even rejected rows and the final end-of-generation checks.
    intervals = sum(len(r["tokens"]) - 1 for r in rows[1:])
    positions = sum(r["targetCalls"] + r["draftCalls"] for r in rows[1:])
    logical = sum(sizes) * 8 * positions
    requested = sum(size * len(ids) for batches in data[1:] for batch in batches
                    for size, ids in zip(sizes, batch))
    print(f"{task}  验证 {sum(map(len, data[1:]))} 批，{positions} 行，{intervals} 个输出间隔，"
          f"批内去重 {1 - requested/logical:.2%}，每间隔 {requested/intervals/1e6:.2f} MB")
    for mib in (768, 2048):
        results = [replay(batches, sizes, mib << 20) for batches in data[1:]]
        for strategy in results[0]:
            req, miss = (sum(x[strategy][i] for x in results) for i in (0, 1))
            if req != requested or not 0 <= miss <= req:
                raise ValueError("路由请求或缓存统计异常")
            print(f"{mib:4} MiB  {strategy:14}  命中 {1 - miss/req:6.2%}  "
                  f"未命中 {miss/intervals/1e6:6.2f} MB/间隔  200 token/s 对应 {miss/intervals*200/1e9:.2f} GB/s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法  python3 -B Tests/TraceExpertRoutes.py 记录目录")
    for task in ("code", "chat"):
        report(Path(sys.argv[1]), task)
