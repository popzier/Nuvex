#!/bin/bash
# Benchmark an installed Debug app on an already booted simulator. No setup or copying.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 2 || $# -gt 4 ]]; then
    echo '用法  Scripts/benchmark-simulator.sh qwen4|qwen3508|qwen352 cpu|repack [线程数 1-8] [输出上限 2-512]' >&2
    echo '可选环境变量  SIMCTL_CHILD_QWEN_BENCH_SUITE=code  SIMCTL_CHILD_QWEN_BENCH_MTP=1  SIMCTL_CHILD_QWEN_BENCH_CHAT=1' >&2
    exit 2
fi
case "$1" in qwen4|qwen3508|qwen352) ;; *) echo '模型参数无效。' >&2; exit 2 ;; esac
case "$1/$2" in qwen4/cpu|qwen4/repack|qwen3508/cpu|qwen352/cpu) ;; *) echo '模拟器仅支持 CPU 和内置 Qwen4 的权重重排。' >&2; exit 2 ;; esac
threads=${3:-4}
tokens=${4:-64}
[[ "$threads" =~ ^[1-8]$ ]] || { echo '线程数应为 1 到 8。' >&2; exit 2; }
[[ "$tokens" =~ ^[1-9][0-9]{0,2}$ ]] && ((tokens >= 2 && tokens <= 512)) || {
    echo '输出上限应为 2 到 512。' >&2; exit 2
}

exec python3 -u - "$1" "$2" "$threads" "$tokens" <<'PY'
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

model, mode, threads, tokens = sys.argv[1:]
device = os.environ.get("SIMULATOR_ID") or "booted"
bundle = os.environ.get("BUNDLE_ID") or "com.example.Nuvex"
chat = os.environ.get("SIMCTL_CHILD_QWEN_BENCH_CHAT") == "1"
suite = os.environ.get("SIMCTL_CHILD_QWEN_BENCH_SUITE", "")
mtp_flag = os.environ.get("SIMCTL_CHILD_QWEN_BENCH_MTP", "")
if suite not in ("", "code"):
    sys.exit("SIMCTL_CHILD_QWEN_BENCH_SUITE 仅支持 code，使用默认题目请留空。")
if mtp_flag not in ("", "0", "1"):
    sys.exit("SIMCTL_CHILD_QWEN_BENCH_MTP 仅支持 0 或 1。")
mtp = mtp_flag == "1"
if mtp and (model != "qwen4" or mode != "repack" or chat):
    sys.exit("MTP 测速仅支持 qwen4 repack 和温度 0，请关闭 SIMCTL_CHILD_QWEN_BENCH_CHAT。")
suffix = ("-code" if suite else "") + ("-chat" if chat else "") + ("-mtp" if mtp else "")
out = Path(".build") / f"sim-{model}-{mode}-{threads}-max{tokens}{suffix}.json"
mode_name = {"cpu": "CPU", "repack": "CPU + 权重重排"}[mode]


def simctl(*args, env=None):
    return subprocess.check_output(["xcrun", "simctl", *args], env=env, text=True, timeout=30).strip()


def read_results(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(data, list) or not all(isinstance(m, dict) and m.get("id") for m in data):
        sys.exit("模拟器测速记录格式错误。")
    return data


def benchmark():
    container = Path(simctl("get_app_container", device, bundle, "data"))
    catalog = json.loads(Path("Core/Resources/Weights.json").read_text(encoding="utf-8"))
    spec = next(item for item in catalog if item["id"] == model)
    for part in spec["files"]:
        path = container / "Documents" / part["name"]
        if not path.is_file() or path.stat().st_size != part["bytes"]:
            sys.exit(f"模拟器中未找到完整的模型文件 {path.name}。")

    metrics = container / "Library/Caches/QwenBench.json"
    previous = {m["id"] for m in read_results(metrics)}
    env = dict(os.environ, SIMCTL_CHILD_QWEN_BENCH="1", SIMCTL_CHILD_QWEN_TEST_MODEL=model,
               SIMCTL_CHILD_QWEN_MODE=mode, SIMCTL_CHILD_QWEN_THREADS=threads, SIMCTL_CHILD_QWEN_TOKENS=tokens)
    launch = simctl("launch", "--terminate-running-process", device, bundle, env=env)
    print(launch)
    pid = re.search(r":\s*([1-9]\d*)$", launch)
    out.parent.mkdir(exist_ok=True)
    seen = []
    deadline = time.monotonic() + 1080
    while time.monotonic() < deadline:
        time.sleep(1)
        data = read_results(metrics)
        if data and data[0]["id"] not in previous:
            ids = [m["id"] for m in data]
            if ids[:len(seen)] != seen or len(set(ids)) != len(ids) or len(data) > 3:
                sys.exit("测速记录被其他任务替换或包含重复记录。")
            for msg in data[len(seen):]:
                if msg.get("model") != spec["title"]:
                    sys.exit("模拟器返回的模型不匹配。")
                note = msg.get("note", "")
                if not msg.get("usage"):
                    sys.exit(note or "应用未返回推理结果。")
                label = note.split(" · ", 1)[0]
                if label != mode_name or f" · {threads} 线程 · " not in note:
                    sys.exit(f"实际运行模式或线程数不匹配，请检查模拟器构建支持的模式。收到 {note}")
                if chat and " · 温度 0.7 · 种子 7319" not in note:
                    sys.exit("应用没有返回温度 0.7 的固定种子测试。请更新模拟器 Debug 构建。")
                if not chat and " · 温度 0.7" in note:
                    sys.exit("本轮请求贪心解码，应用返回了随机采样。")
                if (" · 编程题" in note) != (suite == "code"):
                    sys.exit("测速题目集不匹配，请检查模拟器 Debug 构建。")
                usage = msg["usage"]
                proposed, accepted = usage.get("mtpProposed"), usage.get("mtpAccepted")
                if mtp:
                    if type(proposed) is not int or type(accepted) is not int or not 0 <= accepted <= proposed:
                        sys.exit("缺少有效的 MTP 命中统计，请确认模拟器 Debug 构建已启用 MTP。")
                elif proposed is not None or accepted is not None:
                    sys.exit("本轮未启用 MTP，应用却返回了 MTP 统计。")
                if not seen and msg["answer"].strip() != "5":
                    sys.exit(f"算术题预期输出 5，收到 {msg['answer']!r}。本轮不计入有效速度。")
                if not 1 <= usage["output"] <= int(tokens):
                    sys.exit("输出词元数异常。")
                seen.append(msg["id"])
                print(f"完成 {len(seen)}/3", msg["answer"][:28], note)
            if len(data) == 3:
                return data
            if data[-1].get("resources", {}).get("thermal") == 3:
                sys.exit("设备达到最高热状态，已中止后续测试。")
        if pid:
            try:
                os.kill(int(pid.group(1)), 0)  # Check simulator process liveness only.
            except ProcessLookupError:
                sys.exit("模拟器应用进程已结束，未完成测速。")
    sys.exit("等待测速结果超时，请确认安装了 Debug 版本。")


try:
    data = benchmark()
    print(data[0]["model"], mode, threads, "threads")
    print("输入正文 / 总输入 / 输出 / 首 token 秒 / 输入 tok/s / 输出 tok/s")
    for msg in data:
        u = msg["usage"]
        prefill = (u["input"] - u["cached"]) / u["prefillSeconds"]
        rate = (u["output"] - 1) / u["decodeSeconds"] if u["output"] > 1 else None
        print(u["user"], u["input"], u["output"], round(u["firstTokenSeconds"], 3),
              round(prefill, 2), round(rate, 2) if rate is not None else "—")
    if resources := data[-1].get("resources"):
        print("本次进程内存占用峰值 %.1f MiB，常驻内存峰值 %.1f MiB" % (
            resources["peakFootprint"] / 2**20, resources["residentPeak"] / 2**20))
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("原始记录", out)
except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError, StopIteration, subprocess.SubprocessError) as exc:
    sys.exit(f"模拟器测速失败。{exc}")
PY
