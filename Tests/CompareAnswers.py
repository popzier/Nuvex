#!/usr/bin/env python3
"""逐题检查基准记录与后续运行的模型、问题、回答和词元计数。忽略耗时和内存。"""
import argparse
import json
from pathlib import Path
import sys


def read_samples(path, check_tokens=False):
    messages = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(messages, list) or not messages:
        raise ValueError("需要非空的测速记录数组")
    rows = []
    for i, message in enumerate(messages, 1):
        if not isinstance(message, dict) or not isinstance(message.get("usage"), dict):
            raise ValueError(f"第 {i} 题缺少有效的 usage，推理可能未完成")
        row = {}
        for key in ("model", "question", "answer"):
            value = message.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"第 {i} 题 {key} 缺失或为空")
            row[key] = value
        for key in ("user", "input", "cached", "output"):
            count = message["usage"].get(key)
            if type(count) is not int or count < 0:
                raise ValueError(f"第 {i} 题 usage.{key} 不是有效词元计数")
            row["usage." + key] = count
        if check_tokens:
            ids = message["usage"].get("testTokenIDs")
            # The sampler may make one final decision that emits only EOG.
            if (not isinstance(ids, list) or len(ids) not in (row["usage.output"], row["usage.output"] + 1)
                    or not all(type(t) is int and t >= 0 for t in ids)):
                raise ValueError(f"第 {i} 题缺少完整的 token ID 记录")
            row["usage.testTokenIDs"] = ids
        rows.append(row)
    return rows


def differences(reference, candidate):
    if len(reference) != len(candidate):
        yield f"题目数量不一致，基准 {len(reference)}，实际 {len(candidate)}"
    for i, (expected, actual) in enumerate(zip(reference, candidate), 1):
        for key, value in expected.items():
            other = actual[key]
            if value == other:
                continue
            if isinstance(value, (str, list)):
                pos = next((j for j, (a, b) in enumerate(zip(value, other)) if a != b),
                           min(len(value), len(other)))
                unit = "字符" if isinstance(value, str) else "token ID"
                detail = (f"从第 {pos + 1} 个{unit}开始不同，"
                          f"基准 {value[pos:pos + 16]!r}，实际 {other[pos:pos + 16]!r}")
            else:
                detail = f"基准 {value}，实际 {other}"
            yield f"第 {i} 题 {key} 不一致，{detail}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", action="store_true", help="同时逐项核对调试版采样 ID，包括结束符")
    parser.add_argument("baseline", type=Path, help="基准 JSON")
    parser.add_argument("candidates", type=Path, nargs="+", help="待核对的 JSON，可传入多个文件")
    args = parser.parse_args()
    try:
        reference = read_samples(args.baseline, args.tokens)
    except (OSError, ValueError) as error:
        parser.error(f"基准文件 {args.baseline} 无效，{error}")

    failed = False
    for path in args.candidates:
        try:
            errors = list(differences(reference, read_samples(path, args.tokens)))
        except (OSError, ValueError) as error:
            errors = [str(error)]
        if errors:
            failed = True
            for error in errors:
                print(f"{path}  {error}", file=sys.stderr)
        else:
            print(f"{path}  全部 {len(reference)} 题与基准一致")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
