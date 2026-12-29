"""Compare llama.cpp buffer selections without keeping full paths or conversation logs."""
import argparse
from pathlib import Path
import re

PROJECTIONS = {f"blk.40.ffn_{name}_exps.weight" for name in ("up", "gate", "down")}


def repacked(log):
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r"repack: repack tensor (\S+) with", text))


def check(a, b):
    if a - b != PROJECTIONS or b - a or len(a) != 428:
        raise ValueError(f"预测层的重排差异不符，取消 {sorted(a-b)[:8]}，新增 {sorted(b-a)[:8]}")
    print(f"已确认重排张量 {len(a)} → {len(b)}，仅取消预测层的 gate、up 和 down 专家权重。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("mapped", type=Path)
    parser.add_argument("--save", type=Path, help="保存两组张量名称，供离线检查")
    options = parser.parse_args()
    before, after = repacked(options.original), repacked(options.mapped)
    check(before, after)
    if options.save:
        for mode, tensors in (("repack", before), ("mapped", after)):
            path = options.save / f"mtp-layout-{mode}-tensors.txt"
            path.write_text("\n".join(sorted(tensors)) + "\n", encoding="utf-8")
