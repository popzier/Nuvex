#!/usr/bin/env python3
"""Aggregate independent runs of the three built-in prompts from iOS."""
import argparse
import json
from pathlib import Path
from statistics import median


def measure(path, sampling=False):
    samples = json.loads(path.read_text(encoding="utf-8"))
    if len(samples) != 3 or samples[0]["answer"].strip() != "5":
        raise ValueError(f"{path} 未完成三个问题或算术题不通过")
    usage = [message['usage'] for message in samples]
    if not all(u['input'] > u['cached'] >= 0 and u['prefillSeconds'] > 0 and u['output'] > 0 for u in usage):
        raise ValueError(f"{path} 的词元数或耗时异常")
    if not all(u['output'] > 1 and u['decodeSeconds'] > 0 for u in usage[1:]):
        raise ValueError(f"{path} 缺少连续生成记录")
    signatures = [(s["model"], s["question"], u["input"], u["cached"], u["output"]) for s,u in zip(samples, usage)]
    rates = [(u['output'] - 1) / u['decodeSeconds'] for u in usage[1:]]
    prefill = sum(u['input'] - u['cached'] for u in usage) / sum(u['prefillSeconds'] for u in usage)
    decode = sum(u['output'] - 1 for u in usage[1:]) / sum(u['decodeSeconds'] for u in usage[1:])
    row = (prefill, *rates, decode, usage[2]['firstTokenSeconds'], sum(u['totalSeconds'] for u in usage))
    if sampling:
        if not all(u.get('testTokenIDs') and u.get('testSamplingSeconds', 0) > 0 for u in usage):
            raise ValueError(f"{path} 缺少模拟器调试采样记录")
        if not all(len(u['testTokenIDs']) in (u['output'], u['output'] + 1) for u in usage):
            raise ValueError(f"{path} 采样次数与输出长度不符")
        signatures = [(key, u['testTokenIDs']) for key, u in zip(signatures, usage)]
        decisions = sum(len(u['testTokenIDs']) for u in usage)
        row += (1000 * sum(u['testSamplingSeconds'] for u in usage) / decisions,)
    return signatures, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sampling', action='store_true', help='同时报告所有采样决策的平均耗时，含结束符')
    parser.add_argument('files', nargs='+', type=Path, help='同一测试配置的多次 JSON 记录')
    args = parser.parse_args()
    rows, reference = [], None
    print("文件    输入 tok/s  写作 tok/s  归纳 tok/s  合并输出 tok/s  归纳首词秒  三题总秒" +
          ("  平均采样毫秒" if args.sampling else ""))
    for path in args.files:
        try:
            signature, row = measure(path, args.sampling)
        except (KeyError, ValueError, TypeError, OSError) as error:
            parser.error(str(error))
        if reference is not None and reference != signature:
            parser.error("请按相同模型、提示、复用量和输出长度分组。比较采样时还需相同的 token ID。")
        reference = signature
        rows.append(row)
        print(path.name, *(f"{x:.2f}" for x in row))
    if len(rows) > 1:
        print('中位数', *(f"{median(values):.2f}" for values in zip(*rows)))


if __name__ == "__main__":
    main()
