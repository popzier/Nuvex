"""核对每条独立程序或 App 回答的分页记录，并按原始计数汇总。"""
import argparse
import json
from pathlib import Path

MODES = ("off", "rank", "hint", "touch", "auto", "down")
COUNTERS = ("graphs", "positions", "active", "jobs", "unique", "proposed",
            "hits", "issued", "useful", "pages", "failures", "ready", "faults", "pageins")


def _count(n):
    return type(n) is int and n >= 0


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _max_positions(widths, active):
    # The histogram does not identify the batches selected by auto.
    # Even the largest possible subset cannot exceed this number of rows.
    total = 0
    for width in range(4, 0, -1):
        take = min(active, widths[width - 1])
        total += take * width
        active -= take
    return total


def validate(stats, widths):
    """Validate one answer. Return a copy of the counters for pooling."""
    _require(isinstance(stats, dict), "缺少 paging 字典")
    _require(isinstance(widths, list) and len(widths) == 4 and all(map(_count, widths)),
             "verifiedBatches 或 testDraftBatches 应为四个非负整数")
    for key in ("mode", *COUNTERS):
        _require(_count(stats.get(key)), f"paging.{key} 缺失或不是非负整数")
    s = {key: stats[key] for key in ("mode", *COUNTERS)}
    mode = s["mode"]
    _require(mode < len(MODES), f"未知 paging.mode {mode}")
    graphs = sum(widths)
    positions = sum(i * n for i, n in enumerate(widths, 1))
    _require(s["graphs"] == graphs, f"paging.graphs 应为 {graphs}")
    _require(s["positions"] == positions, f"paging.positions 应为 {positions}")
    _require(s["failures"] == 0, "paging.failures 非零，有页面提示失败")
    active = s["active"]
    if mode == 4:
        _require(active <= graphs, "paging.active 超过总批数")
    else:
        _require(active == (graphs if mode else 0), "paging.active 与模式或总批数不符")
    if not active:
        for key in ("jobs", "unique", "proposed", "hits", "issued", "useful", "pages", "ready"):
            _require(s[key] == 0, f"没有启用的批次时 paging.{key} 应为零")
        return s

    layers = 40 if mode == 5 else 39
    jobs = layers * active
    max_rows = layers * _max_positions(widths, active)
    _require(s["jobs"] == jobs, f"paging.jobs 应为 {jobs}")
    # Every row uses eight distinct experts. Deduplication is local to one
    # layer and batch, never shared across batches or across layers.
    unique, proposed, hits = s["unique"], s["proposed"], s["hits"]
    issued, useful = s["issued"], s["useful"]
    _require(8 * jobs <= unique <= 8 * max_rows, "paging.unique 超出逐层去重后的范围")
    _require(s["ready"] <= jobs, "paging.ready 超过 jobs")
    if mode == 5:
        _require(proposed == hits == unique, "down 模式的 proposed、hits 应等于 unique")
    else:
        _require(proposed <= 2 * max_rows, "paging.proposed 超过每层每行两个专家的预算")
    _require(hits <= min(proposed, unique), "paging.hits 超过推荐或实际需求")
    if mode == 1:
        _require(proposed > 0, "rank 模式没有生成推荐")
        _require(not (issued or useful or s["pages"]), "rank 模式的 issued、useful、pages 应为零")
    _require(issued <= proposed, "paging.issued 超过 proposed")
    _require(useful <= min(issued, hits), "paging.useful 超过 issued 或 hits")
    _require(hits - useful <= proposed - issued, "未发出的推荐不足以解释 hits 与 useful 的差额")
    # An expired job can leave a partially issued expert with counted pages.
    _require(s["pages"] >= issued, "paging.pages 少于完整发出的推荐数")
    _require(proposed or not s["pages"], "没有推荐时 paging.pages 应为零")
    return s


def validate_answer(row):
    """Read standalone results or the corresponding Debug App usage fields."""
    _require(isinstance(row, dict), "回答应为字典")
    if "usage" in row:
        usage = row["usage"]
        _require(isinstance(usage, dict), "缺少 App 的 usage 字典")
        stats = usage.get("paging", usage.get("testPaging", row.get("paging")))
        return validate(stats, usage.get("testDraftBatches"))
    return validate(row.get("paging"), row.get("verifiedBatches"))


def summarize(rows):
    """Pool numerators and denominators. Undefined rates stay null."""
    _require(isinstance(rows, list) and rows, "需要非空回答数组")
    total = dict.fromkeys(COUNTERS, 0)
    for i, row in enumerate(rows, 1):
        try:
            s = validate_answer(row)
            _require(total.setdefault("mode", s["mode"]) == s["mode"], "同一次运行混用了不同的 paging.mode")
        except ValueError as exc:
            raise ValueError(f"第 {i} 题，{exc}") from exc
        for key in COUNTERS:
            total[key] += s[key]
    for name, num, den in (("precision", "hits", "proposed"), ("coverage", "hits", "unique"),
                           ("readyRate", "ready", "jobs"), ("issuedRate", "issued", "proposed"),
                           ("issuedPrecision", "useful", "issued"), ("issuedCoverage", "useful", "unique")):
        total[name] = total[num] / total[den] if total[den] else None
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--mode", choices=MODES, help="核对实际运行的策略")
    args = parser.parse_args()
    results = []
    for path in args.files:
        try:
            total = summarize(json.loads(path.read_text(encoding="utf-8")))
            _require(args.mode is None or MODES[total["mode"]] == args.mode, "实际 paging.mode 与指定策略不符")
        except (OSError, ValueError) as exc:
            parser.error(f"{path}，{exc}")
        results.append(dict(file=str(path), **total))
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
