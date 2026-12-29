"""Validate single-user Qwen4 predictions before reporting the layout comparison."""
import json
from pathlib import Path
from statistics import mean
import sys

from CompareAnswers import differences, read_samples
from CheckPredictionLayout import check

SAVED = Path(__file__).resolve().parents[1] / "Docs" / "Measurements"


def verify(folder):
    check(*(set((folder / f"mtp-layout-{mode}-tensors.txt").read_text().splitlines())
            for mode in ("repack", "mapped")))
    control = read_samples(SAVED / "app-mtp-code-plain-2.json", True)
    for layout in ("repack", "mapped"):
        seconds = steps = hits = proposed = 0
        rates, memory, rss, first, elapsed = [], [], [], [], []
        for k in (1, 2):
            path = folder / f"mtp-layout-{layout}-{k}.json"
            errors = list(differences(control, read_samples(path, True)))
            if errors:
                raise ValueError(f"{path.name} " + "\n".join(errors))
            rows = json.loads(path.read_text(encoding="utf-8"))
            first.append(rows[0]["usage"]["firstTokenSeconds"])
            memory.append(rows[-1]["memory"]["phys_footprint"] / 2**20)
            rss.append(rows[-1]["memory"]["resident_size"] / 2**20)
            elapsed.append(sum(r["usage"]["totalSeconds"] for r in rows))
            n = t = 0
            for row in rows[1:]:
                u = row["usage"]
                h, p = u["mtpAccepted"], u["mtpProposed"]
                if (u["output"] != 256 or not 0 <= h <= p <= 254 or not 254 <= p + h <= 255
                        or u["decodeSeconds"] <= 0 or u["totalSeconds"] <= u["decodeSeconds"]):
                    raise ValueError(f"{path.name} 统计无效")
                n += u["output"] - 1
                t += u["decodeSeconds"]
                hits += h
                proposed += p
            rates.append(n / t)
            steps += n
            seconds += t
        print(f"{layout} 两轮 {rates[0]:.2f} / {rates[1]:.2f}，合并 {steps/seconds:.2f} token/s，"
              f"命中 {hits}/{proposed}，首题首词均值 {mean(first):.3f} 秒，三题均值 {mean(elapsed):.2f} 秒，"
              f"末题进程占用均值 {mean(memory):.1f} MiB，常驻均值 {mean(rss):.1f} MiB")


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]) if len(sys.argv) > 1 else SAVED)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        sys.exit(str(exc))
