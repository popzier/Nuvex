#!/usr/bin/env python3
"""Estimate weight traffic per one-sequence decode step for the pinned Qwen4 GGUF."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
MAX_HEADER = 16 * 1024**2
# ggml_type -> (elements/block, bytes/block), including scales and block metadata.
# Only formats present in the app's UD-IQ1_S trunk are needed.
BLOCKS = {
    0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176),
    16: (256, 66), 17: (256, 74), 19: (256, 50), 20: (32, 18),
    29: (256, 56), 30: (1, 2),
}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_header(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_HEADER)
    pos = 0

    def take(length):
        nonlocal pos
        start = pos
        pos += length
        require(pos <= len(data), "表头不足或超过 16 MiB，请确认首个下载块已完成")
        return start

    def number(fmt):
        return struct.unpack_from("<" + fmt, data, take(struct.calcsize("<" + fmt)))[0]

    def string():
        length = number("Q")
        start = take(length)
        return data[start:pos].decode()

    def field(keep):
        kind = number("I")
        if kind == 8:
            return string()
        if kind != 9:
            return number(SCALARS[kind])
        kind, count = number("I"), number("Q")
        if kind == 8:
            # Skip the tokenizer tables without constructing strings.
            for _ in range(count):
                take(number("Q"))
        elif keep:
            require(count <= 65536, "模型配置数组过长")
            return [number(SCALARS[kind]) for _ in range(count)]
        else:
            take(count * struct.calcsize("<" + SCALARS[kind]))
        return None

    require(number("4s") == b"GGUF" and number("I") == 3, "请指定 GGUF v3 主片")
    n_tensors, n_keys = number("Q"), number("Q")
    require(0 < n_tensors <= 10000 and 0 < n_keys <= 4096, "表头数量异常")
    meta = {}
    for _ in range(n_keys):
        key = string()
        meta[key] = field(key.startswith("qwen4exp."))
    require(meta["general.architecture"] == "qwen4exp" and meta["general.file_type"] == 24
            and meta["split.no"] == 0 and meta["split.count"] == 2,
            "需要项目指定的 Qwen4-35B-A3B UD-IQ1_S 主片")
    alignment = meta.get("general.alignment", 32)
    require(alignment == 32, "主片对齐方式与清单不符")

    tensors = {}
    end = 0
    for _ in range(n_tensors):
        name, rank = string(), number("I")
        require(1 <= rank <= 4 and name not in tensors, "张量名重复或维度异常")
        shape = tuple(number("Q") for _ in range(rank))
        kind, offset = number("I"), number("Q")
        require(kind in BLOCKS, f"未支持的 ggml_type {kind}")
        width, size = BLOCKS[kind]
        require(min(shape) > 0 and shape[0] % width == 0, f"{name} 量化块未对齐")
        require(offset == end, f"{name} 偏移错误")
        byte_count = math.prod(shape) // width * size
        tensors[name] = (shape, byte_count)
        end += (byte_count + alignment - 1) // alignment * alignment
    start = (pos + alignment - 1) // alignment * alignment
    return meta, tensors, start, start + end


def estimate(path, expected_size, rate):
    meta, tensors, start, size = read_header(path)
    require(size == expected_size, "张量布局与 Weights.json 的主片大小不符")
    trunk = meta["qwen4exp.block_count"] - meta["qwen4exp.nextn_predict_layers"]
    recurrent = meta["qwen4exp.attention.recurrent_layers"][:trunk]
    ratios = meta["qwen4exp.attention.compress_ratios"][:trunk]
    experts = meta["qwen4exp.expert_count"]
    used = meta["qwen4exp.expert_used_count"]
    require((trunk, experts, used) == (40, 256, 8) and len(recurrent) == len(ratios) == trunk,
            "层数或专家数与项目模型不符")
    dense = Counter()
    omitted = Counter()
    routed = [0] * trunk
    expert_sets = [set() for _ in range(trunk)]
    for name, (shape, n) in tensors.items():
        if name == "token_embd.weight":
            omitted["input_embedding"] += n
        elif name == "output.weight":
            dense["output_projection"] += n
        elif name.startswith("output_hc_"):
            dense["hyper_connections"] += n
        else:
            prefix, index, suffix = name.split(".", 2)
            i = int(index)
            require(prefix == "blk" and 0 <= i < meta["qwen4exp.block_count"], name)
            if i >= trunk:
                omitted["mtp"] += n
            elif suffix.endswith("_exps.weight"):
                require(len(shape) == 3 and shape[2] == experts and n % experts == 0, name)
                expert_sets[i].add(suffix)
                routed[i] += n
            elif suffix.endswith("_shexp.weight"):
                dense["shared_expert"] += n
            elif suffix == "ffn_gate_inp.weight":
                dense["router"] += n
            elif suffix.startswith("hc_"):
                dense["hyper_connections"] += n
            elif suffix.startswith("ple_"):
                dense["ple_projection_norm_conv"] += n
            elif suffix.startswith("indexer."):
                require(not recurrent[i] and ratios[i] > 0, name)
                dense["qsa_indexer"] += n
            elif suffix.startswith(("attn_", "ssm_")):
                dense["linear_attention" if recurrent[i] else "full_attention"] += n
            else:
                raise ValueError(f"无法归类 {name}")
    expected = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}
    require(all(names == expected for names in expert_sets), "路由专家矩阵不完整")
    require(dense["output_projection"] > 0 and omitted["input_embedding"] > 0,
            "此估算需要独立的输入嵌入与输出投影")
    dense_bytes = sum(dense.values())
    active_bytes = sum(n // experts * used for n in routed)
    total = dense_bytes + active_bytes
    return {
        "header_and_padding_bytes": start, "tensor_count": len(tensors),
        "trunk_layers": trunk, "linear_layers": sum(recurrent), "full_layers": trunk - sum(recurrent),
        "experts_per_layer": experts, "active_experts_per_layer": used,
        "dense_breakdown_bytes": dict(dense), "excluded_first_shard_bytes": dict(omitted),
        "all_routed_bytes": sum(routed), "dense_bytes": dense_bytes, "active_routed_bytes": active_bytes,
        "bytes_per_token": total, "tokens_per_second": rate, "estimated_GB_per_second": total * rate / 1e9,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="主片或下载目录中的 data 文件")
    parser.add_argument("--rate", type=int, default=200, help="单路解码目标词元数/秒，默认 200")
    parser.add_argument("--json", action="store_true", help="输出逐项字节数，供自动测试")
    args = parser.parse_args()
    try:
        require(args.rate > 0, "目标速率应为正整数")
        catalog = json.loads((ROOT / "Core/Resources/Weights.json").read_text(encoding="utf-8"))
        spec = next(m for m in catalog if m["id"] == "qwen4")["files"][0]
        path = args.path or ROOT / "Models" / spec["name"]
        if not args.path and not path.is_file():
            path = path.parent / ("." + path.name + ".parts") / "data"
            require((path.parent / "0").is_file(), "未找到主片，或首个下载块尚未就绪")
        result = estimate(path, spec["bytes"], args.rate)
    except (OSError, ValueError, KeyError, StopIteration, TypeError, OverflowError, struct.error) as error:
        parser.error(f"无法分析主片。{error}")
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    print(f"表头来源 {path}")
    print("{trunk_layers} 层主干，{linear_layers} 层线性注意力，{full_layers} 层全注意力。"
          "每层 {experts_per_layer} 个路由专家，激活 {active_experts_per_layer} 个。".format(**result))
    print("每个词元的密集权重 {dense_bytes:,} B，加激活专家 {active_routed_bytes:,} B，"
          "合计 {bytes_per_token:,} B。".format(**result))
    print("假设每步从内存读一遍这些权重，{tokens_per_second} token/s 对应约 "
          "{estimated_GB_per_second:.2f} GB/s。缓存复用和额外开销会改变实际流量。".format(**result))


if __name__ == "__main__":
    main()
