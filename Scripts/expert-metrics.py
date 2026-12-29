#!/usr/bin/env python3
"""Report per-step timing for the iOS simulator MoE scheduling experiments."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

source = Path(__file__).resolve().parents[1] / "Docs/Measurements/sim-expert-queue.csv"
measurements = defaultdict(list)
with source.open(newline="") as stream:
    for row in csv.DictReader(stream):
        # Skip the first 12 graph evaluations, including prompt setup.
        if int(row["sample"]) > 12:
            key = row["run"], int(row["tiles_per_expert"])
            measurements[key].append((float(row["expert_ms"]), float(row["graph_ms"])))

print("轮次  每专家分块数  样本数  专家中位毫秒  整张计算图中位毫秒")
groups = defaultdict(list)
for (run, tiles), rows in sorted(measurements.items()):
    print(run, tiles or "原版", len(rows), *(f"{median(x):.3f}" for x in zip(*rows)))
    if run.startswith(("fewer-", "chunks-warm-")):
        groups[run.rsplit("-", 1)[0], tiles].extend(rows)

print("复测分组  每专家分块数  样本数  专家平均毫秒  整张计算图平均毫秒")
for (group, tiles), rows in sorted(groups.items()):
    print(group, tiles or "原版", len(rows), *(f"{mean(x):.3f}" for x in zip(*rows)))
