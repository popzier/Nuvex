"""Check paired four-token target traces and break down the relevant projections."""
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median
import sys

import CompareMTP

SAVED = Path(__file__).resolve().parents[1] / "Docs" / "Measurements"


def trace(path, *, team_shape=None):
    nodes, timings, graphs, dispatch = {}, Counter(), [], []
    coverage = None
    phases, groups = [], {}
    for line in path.read_text().splitlines():
        kind, *fields = line.split("|")
        if kind == "TEAM_PATH" and team_shape is not None:
            step, n = map(int, fields)
            if step != len(phases) or n <= 0:
                raise ValueError(f"{path} 同步计数异常")
            phases.append(n)
        elif kind == "TEAM_GROUP" and team_shape is not None:
            first, last, visits = map(int, fields)
            if first in groups or visits != 32 or not first < last <= first+9:
                raise ValueError(f"{path} 融合组记录异常")
            groups[first] = last
        elif kind == "VERIFY_PATH":
            dispatch.append(tuple(map(int, fields)))
        elif kind == "CORE_PATH":
            expanded, private = map(int, fields)
            if coverage is not None or not 0 <= expanded <= 704 or not 0 <= private <= 960:
                raise ValueError(f"{path} 路径计数不符")
            coverage = expanded, private
        elif kind == "GRAPH_TIME":
            i, duration, expert, faults, pageins = fields
            if (int(i) != len(graphs) or not isfinite(float(duration)) or
                    not 0 < float(expert) < float(duration) or min(int(faults), int(pageins)) < 0):
                raise ValueError(f"{path} 验证图记录错误")
            graphs.append(float(duration))
        elif kind == "OP_TIME":
            i, op, name, source, dtype, width, batch, elapsed, wait = fields
            usec = float(elapsed)
            if (int(i) in nodes or not isfinite(usec) or not 0 <= float(wait) <= usec or
                    (name == "model.input_embed" and int(batch) != 4)):
                raise ValueError(f"{path} 节点或计时无效")
            nodes[int(i)] = (op, name, source, dtype, width, batch)
            if op == "MUL_MAT":
                key = dtype
            elif op == "MUL_MAT_ID":
                key = "experts"
            elif op == "GATED_DELTA_NET":
                key = "delta"
            else:
                key = "other"
            timings[key] += usec/1000
            timings["wait"] += float(wait)/1000
            timings["all"] += usec/1000
        else:
            raise ValueError(f"{path} 未知记录 {kind}")
    if (len(graphs) != 32 or len(dispatch) != 1 or dispatch[0][:2] != (1280, 704)
            or dispatch[0][2] <= 0 or (team_shape is None and len(nodes) != 2722)):
        raise ValueError(f"{path} 四行验证图未完全覆盖")
    if team_shape is not None:
        if len(phases) != 32 or len(set(phases)) != 1 or phases[0] < len(nodes)-1:
            raise ValueError(f"{path} 未覆盖 32 次相同形状的八线程图")
        check_groups(team_shape, groups, nodes)
        timings.update(phase=phases[0], groups=len(groups), dispatches=len(nodes))
    # Each of 2,722 node means was rounded to 1e-5 us, the graph times to 1e-6 ms.
    if not isclose(timings["all"], mean(graphs), abs_tol=0.000015):
        raise ValueError(f"{path} 节点计时合计与图计时不符")
    timings["median"] = median(graphs)
    return nodes, timings, coverage


def check_groups(reference, groups, nodes):
    """Require all original calls, allowing only explicitly traced group tails."""
    merged = set()
    allowed = {"GET_ROWS", "SUM_ROWS", "CLAMP", "DIV", "ADD", "MUL", "SCALE", "SQRT", "UNARY"}
    for first, last in sorted(groups.items()):
        if first not in nodes or first not in reference or last not in reference:
            raise ValueError("融合组缺少起止节点")
        group = [i for i in range(first, last+1) if i in reference]
        if reference[first][0] == "SSM_CONV":
            if last != first+1 or reference[last][0] != "UNARY" or reference[last][4] != "8192":
                raise ValueError("卷积融合形状不符")
        elif len(group) > 8 or any(reference[i][0] not in allowed or int(reference[i][4]) > 32 for i in group):
            raise ValueError("小算子范围不符")
        if merged.intersection(group):
            raise ValueError("融合组重叠")
        merged.update(group[1:])
    if nodes != {k: v for k, v in reference.items() if k not in merged}:
        raise ValueError("融合组以外的图路径不一致")


def verify(folder):
    reference = CompareMTP.load(SAVED / "sim-state-code-baseline.json", True)
    shape = plan = None
    stats = []
    variants = ["old", "new"]
    if any((folder / f"coverage.{suffix}").is_file() for suffix in ("txt", "json")):
        variants.append("coverage")
    for variant in variants:
        rows = CompareMTP.load(folder / (variant + ".json"), False)
        CompareMTP.compare(reference, rows)
        if any(r["mode"] != "mtp3" or r["draftBands"] != 24 for r in rows):
            raise ValueError("需使用固定三个候选及 24 个区间")
        proposed = [[r[key] for key in CompareMTP.HISTOGRAMS] for r in rows]
        nodes, times, counters = trace(folder / (variant + ".txt"))
        if shape is not None and (nodes != shape or proposed != plan):
            raise ValueError("两组计算图或投机验证批次不一致")
        shape, plan = nodes, proposed
        if variant == "coverage":
            if counters is None:
                raise ValueError("缺少独立的投影和循环状态计数")
            expanded, dropped = counters
        else:
            stats.append(times)
    lines = ["| 四行验证耗时，毫秒 | 上一版 | 新版 |", "| --- | ---: | ---: |"]
    for key, label in (("q5_K", "Q5_K 投影"), ("bf16", "BF16 投影"), ("delta", "循环层"),
                       ("q4_K", "Q4_K 投影"), ("q8_0", "Q8_0 投影"), ("f32", "FP32 投影"),
                       ("experts", "专家运算"), ("other", "其余节点"), ("all", "整图平均"),
                       ("wait", "其中线程 0 末尾等待"), ("median", "整图中位数")):
        lines.append(f"| {label} | {stats[0][key]:.3f} | {stats[1][key]:.3f} |")
    if "coverage" in variants:
        lines.extend(["", f"额外的路径检查中，BF16 投影复用扩展输入 {expanded}/704 次，"
                      f"循环层跳过临时状态写入 {dropped}/960 次。"])
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法  python3 -B Tests/VerifyCore.py 记录目录")
    print(verify(Path(sys.argv[1])))
